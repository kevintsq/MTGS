#-------------------------------------------------------------------------------#
# MTGS: Multi-Traversal Gaussian Splatting (https://arxiv.org/abs/2503.12552)   #
# Source code: https://github.com/OpenDriveLab/MTGS                             #
# Copyright (c) OpenDriveLab. All rights reserved.                              #
#-------------------------------------------------------------------------------#
from nuplan_scripts.utils.console import say
import time
import copy
import gc
import dataclasses
import os
import signal
import shutil
import threading
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal, Type

import torch
from torch.optim.adam import adam as _adam_functional
from nerfstudio.engine.trainer import Trainer, TrainerConfig
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.utils.decorators import check_main_thread
from nerfstudio.engine.callbacks import TrainingCallbackAttributes
from nerfstudio.utils import profiler, writer

from mtgs.custom_viewer.viewer import Viewer
from mtgs.utils.ckpt_io import load_ckpt

class CustomOptimizers(Optimizers):
    """Optimizers with batched zero_grad / Adam steps.

    MTGS gives every rigid object its own ~8 parameter groups, each with its own fused
    Adam, so a block with 320 objects steps ~2500 optimizers per iteration. Calling
    zero_grad()/step() on each one is pure Python overhead: on torch (A100) it was 34%
    of the main thread and the GPU sat at 30% utilisation. Here all groups that share
    the same hyper-parameters are stepped with ONE fused Adam call on the optimizers'
    own state tensors -- the same kernel and the same math as stepping them one by one.
    Groups with a grad clip, or any call while the GradScaler is enabled, take the
    original per-optimizer path."""

    def zero_grad_some(self, param_groups) -> None:
        for name in param_groups:
            for pg in self.optimizers[name].param_groups:
                for p in pg["params"]:
                    p.grad = None

    def optimizer_scaler_step_some(self, grad_scaler, param_groups) -> None:
        if grad_scaler.is_enabled():
            return super().optimizer_scaler_step_some(grad_scaler, param_groups)
        fallback, buckets = [], {}
        for name in param_groups:
            opt = self.optimizers[name]
            if self.config[name]["optimizer"].max_norm is not None or not isinstance(opt, torch.optim.Adam):
                fallback.append(name)
                continue
            for pg in opt.param_groups:
                if pg.get("amsgrad") or pg.get("differentiable") or not pg.get("fused"):
                    fallback.append(name)
                    break
            else:
                for pg in opt.param_groups:
                    key = (float(pg["lr"]), tuple(pg["betas"]), pg["eps"], pg["weight_decay"],
                           bool(pg.get("maximize", False)), bool(pg.get("decoupled_weight_decay", False)))
                    b = buckets.setdefault(key, ([], [], [], [], []))
                    for p in pg["params"]:
                        if p.grad is None:
                            continue
                        st = opt.state[p]
                        if len(st) == 0:   # same initialisation as Adam._init_group (fused)
                            st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                            st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                            st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        b[0].append(p); b[1].append(p.grad); b[2].append(st["exp_avg"])
                        b[3].append(st["exp_avg_sq"]); b[4].append(st["step"])
                # LR schedulers check that optimizer.step() ran before scheduler.step()
                opt._opt_called = True
        for (lr, (beta1, beta2), eps, wd, maximize, decoupled), (ps, gs, m1, m2, steps) in buckets.items():
            if not ps:
                continue
            _adam_functional(ps, gs, m1, m2, [], steps, foreach=False, capturable=False,
                                  differentiable=False, fused=True, grad_scale=None, found_inf=None,
                                  has_complex=False, decoupled_weight_decay=decoupled, amsgrad=False,
                                  beta1=beta1, beta2=beta2, lr=lr, weight_decay=wd, eps=eps,
                                  maximize=maximize)
        if fallback:
            super().optimizer_scaler_step_some(grad_scaler, fallback)

    def scheduler_step_all(self, step: int) -> None:
        """Run step for all schedulers.
        We disable the lr logging for MTGS model.

        Args:
            step: the current step
        """
        # ~2500 LambdaLR schedulers, but only a handful of distinct (config, lr_init)
        # pairs: the multiplier depends on nothing else. Step one scheduler per pair and
        # hand its learning rates to the others -- the same values LambdaLR would set.
        cache = self.__dict__.setdefault("_sched_keys", {})
        leaders = {}
        for name, s in self.schedulers.items():
            ent = cache.get(name)
            if ent is None or ent[0] is not s:
                ok = type(s) is torch.optim.lr_scheduler.LambdaLR
                ent = (s, (repr(self.config[name]["scheduler"]), tuple(s.base_lrs)) if ok else None)
                cache[name] = ent
            if ent[1] is None:
                s.step()
                continue
            key = (ent[1], s.last_epoch)
            lead = leaders.get(key)
            if lead is None:
                s.step()
                leaders[key] = s._last_lr
                continue
            s.last_epoch += 1
            s._step_count += 1
            for pg, lr in zip(s.optimizer.param_groups, lead):
                pg["lr"] = lr
            s._last_lr = list(lead)


def _release_pinned_cache():
    """Return the freed pinned blocks of the previous checkpoint snapshot to the system. PyTorch's pinned host
    allocator caches freed blocks (rounded up to powers of two) and never releases them; the gaussian count grows
    between saves, so every save needed larger blocks and the old ones stayed: 48 GB of page-locked host memory
    on pn_w2_09 (2026-11-13; trainings went from ~8 MB to ~20 MB of host RAM per camera image). Called once the
    writer thread is done with the snapshot, so at most one snapshot is held at a time."""
    empty = getattr(torch._C, "_host_emptyCache", None)
    if empty is not None:
        gc.collect()
        empty()


# CUDA tensors of at least this size go to pageable host memory in a checkpoint snapshot (exact size, blocking copy);
# smaller ones to pinned memory (non-blocking), which PyTorch's caching host allocator rounds up to a power of two:
# pinned only, the snapshot took 1.9x the checkpoint (a 2.0 GB features_rest got a 4 GB block; 4.94 GB for a 2.64 GB
# file on fpt_bx_00), ~60 GB for pv_area0806's 31 GB.
_SNAPSHOT_PINNED_MAX = 64 << 20


def _snapshot_bytes(obj) -> int:
    """Host bytes a checkpoint snapshot of obj takes (see _SNAPSHOT_PINNED_MAX)."""
    if torch.is_tensor(obj):
        if not obj.is_cuda:
            return 0
        n = obj.numel() * obj.element_size()
        return n if n >= _SNAPSHOT_PINNED_MAX else (1 << max(n - 1, 0).bit_length() if n > 0 else 0)
    if isinstance(obj, dict):
        return sum(_snapshot_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_snapshot_bytes(v) for v in obj)
    return 0


def _host_bytes_available():
    """Bytes this process may still allocate on the host: MemAvailable, capped by the cgroup's memory limit when it
    runs under one (Slurm jobs; cgroup v2, else v1). None when nothing can be read."""
    vals = []
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    vals.append(int(line.split()[1]) * 1024); break
    except OSError:
        pass
    try:
        with open("/proc/self/cgroup") as f:
            cg = [l.strip().split(":", 2) for l in f]
        for hier, ctrl, path in cg:
            if hier == "0" and ctrl == "":                                   # cgroup v2
                base = Path("/sys/fs/cgroup") / path.lstrip("/")
                lim, cur = (base / "memory.max").read_text().strip(), (base / "memory.current").read_text().strip()
                if lim != "max":
                    vals.append(int(lim) - int(cur))
            elif "memory" in ctrl.split(","):                                # cgroup v1
                base = Path("/sys/fs/cgroup/memory") / path.lstrip("/")
                lim, cur = int((base / "memory.limit_in_bytes").read_text()), int((base / "memory.usage_in_bytes").read_text())
                if lim < (1 << 60):
                    vals.append(lim - cur)
    except (OSError, ValueError):
        pass
    return min(vals) if vals else None


@dataclass
class CustomTrainerConfig(TrainerConfig):
    _target: Type = field(default_factory=lambda: CustomTrainer)

    def get_base_dir(self) -> Path:
        # once the base_dir is set, use it
        if hasattr(self, 'base_dir'):
            return Path(self.base_dir)
        else:
            return super().get_base_dir()

    def set_base_dir(self, base_dir: Path) -> None:
        self.base_dir = base_dir

class CustomTrainer(Trainer):
    config: CustomTrainerConfig
    optimizers: CustomOptimizers

    def __init__(self, config: CustomTrainerConfig, **kwargs):
        super().__init__(config, **kwargs)
        # Preemption safety (2026-10-29). MTGS_CKPT_MIRROR=<dir on persistent storage>: every periodic
        # checkpoint is also copied there (latest only, written as .tmp then renamed), and on SIGTERM
        # (Slurm preemption: SIGTERM, then SIGKILL after KillWait = 30 s on torch) the state after the
        # last finished step is saved straight into the mirror and the process exits 143.
        # background_reconstruction.py resumes from the mirror when it holds a checkpoint.
        self._mirror = Path(os.environ["MTGS_CKPT_MIRROR"]) if os.environ.get("MTGS_CKPT_MIRROR") else None
        self._term = False
        self._writer = None        # background thread writing the last checkpoint (local file, then mirror)
        self._save_error = None    # its failure, raised by the next save so a dead disk still stops the run
        if self._mirror is not None:
            self._mirror.mkdir(parents=True, exist_ok=True)
            for f in self._mirror.glob(".step-*.partial"):   # left by a copy that was killed mid-way
                f.unlink()
            signal.signal(signal.SIGTERM, self._on_sigterm)

    def train(self) -> None:
        # resumed from the run's own final checkpoint (export-only rerun): no loop, no log writer -- just write the
        # final checkpoint back so the export finds it (nerfstudio's writer divides by max_iter = 0 otherwise)
        if os.environ.get("MTGS_RESUMED") == "1" and self.config.max_num_iterations == 0:
            self.training_state = "completed"
            self.save_checkpoint(self.step)
            say(f"[resume] run already finished at step {self.step}: final checkpoint rewritten, nothing to train", style="bold yellow")
            return
        super().train()

    def _after_train(self) -> None:
        # a run resumed from its final checkpoint performs no step, so nerfstudio's log writer never saw a step and
        # write_out_storage() raises KeyError('step') right after the final save (manco it_w2_13, 2026-10-30)
        from nerfstudio.utils import writer as _w
        _w.GLOBAL_BUFFER.setdefault("step", self.step)
        if not _w.GLOBAL_BUFFER.get("max_iter"):   # 0 steps left -> its progress line divides by max_iter (Civo w2_02)
            _w.GLOBAL_BUFFER["max_iter"] = 1
        super()._after_train()

    def _on_sigterm(self, signum, frame):
        # A full checkpoint (model + Adam state) is ~12 GB for a 6-pass block: it cannot reach network storage
        # inside Slurm's 30 s KillWait (measured on Civo 2026-10-29: 1.1 of 11.8 GB written). By default just
        # stop; the run resumes from the last periodic mirror. MTGS_SIGTERM_SAVE=1 tries the save anyway.
        if os.environ.get("MTGS_SIGTERM_SAVE") == "1":
            self._term = True
            say("[preempt] SIGTERM received: saving to the mirror at the next step boundary", style="bold yellow")
        else:
            say("[preempt] SIGTERM received: exiting; resume will use the last mirrored checkpoint", style="bold yellow")
            os._exit(143)

    def _ckpt_dict(self, step: int, completed: bool) -> dict:
        d = {
            "step": step,
            "pipeline": self.pipeline.module.state_dict() if hasattr(self.pipeline, "module") else self.pipeline.state_dict(),  # type: ignore
        }
        if not completed:
            d["optimizers"] = {k: v.state_dict() for (k, v) in self.optimizers.optimizers.items()}
            d["schedulers"] = {k: v.state_dict() for (k, v) in self.optimizers.schedulers.items()}
            d["scalers"] = self.grad_scaler.state_dict()
        return d

    @staticmethod
    def _state_of_live_groups(state: dict, live: dict, what: str) -> dict:
        """The checkpoint's optimizer / scheduler states of the parameter groups this model has.
        A model resumed with other submodels than the checkpoint was trained with has no group for some states: with
        MTGS_MASK_VEHICLES=1 the scene graph builds no rigid_object_* submodels, and a checkpoint trained without the
        mask carries ~8 states per vehicle. load_pipeline skips their parameters ("Skipping loading of submodel"), but
        nerfstudio's load_optimizers indexes every checkpoint key and died with KeyError (pn_pit06s continuation,
        torch job 25910165, 2026-12-07). Those states are left out and reported; groups without a state start fresh."""
        gone = [k for k in state if k not in live]
        if gone:
            fam = {}
            for k in gone:
                f = "rigid_object_*" if k.startswith("rigid_object_") else k.split(".")[0]
                fam[f] = fam.get(f, 0) + 1
            say(f"[resume] {len(gone)} {what} states belong to parameter groups this model does not have and are not loaded: {fam}")
        fresh = [k for k in live if k not in state]
        if fresh:
            say(f"[resume] {len(fresh)} {what} groups have no state in the checkpoint and start fresh: {fresh[:8]}")
        return {k: v for k, v in state.items() if k in live}

    @staticmethod
    def _host_snapshot(obj):
        """The checkpoint dict with every tensor on the host. CUDA tensors go into pinned buffers by non-blocking
        copies queued behind the step's kernels (one D2H pass); the writer thread then serialises the local file
        and the mirror from these buffers, so the training thread never waits for the disk and the mirror is not
        a read-back of the local file."""
        if torch.is_tensor(obj):
            if obj.is_cuda:
                if obj.numel() * obj.element_size() >= _SNAPSHOT_PINNED_MAX:
                    h = torch.empty_like(obj, device="cpu")   # large: exact-size pageable buffer, blocking copy (seconds per save)
                    h.copy_(obj)
                    return h
                try:
                    h = torch.empty_like(obj, device="cpu", pin_memory=True)
                except RuntimeError:   # no pinned memory left: pageable buffer, blocking copy
                    h = torch.empty_like(obj, device="cpu")
                h.copy_(obj, non_blocking=h.is_pinned())
                return h
            return obj.clone()
        if isinstance(obj, dict):
            return type(obj)((k, CustomTrainer._host_snapshot(v)) for k, v in obj.items())
        if isinstance(obj, (list, tuple)):
            return type(obj)(CustomTrainer._host_snapshot(v) for v in obj)
        return copy.deepcopy(obj)

    @staticmethod
    def _bf16_moments(host: dict) -> dict:
        """MTGS_MIRROR_BF16=1: the mirror stores Adam's exp_avg / exp_avg_sq as bf16 (half the mirror bytes); the
        optimizer casts them back to the parameter dtype on load. Off by default: a run resumed from such a mirror is
        not bit-identical to an uninterrupted one."""
        d = dict(host)
        if "optimizers" in d:
            d["optimizers"] = {
                name: {**sd, "state": {i: {k: v.to(torch.bfloat16) if k in ("exp_avg", "exp_avg_sq") else v
                                           for k, v in st.items()} for i, st in sd["state"].items()}}
                for name, sd in d["optimizers"].items()}
        return d

    def _write_checkpoint(self, host: dict, copied: torch.cuda.Event, ckpt_path: Path, step: int) -> None:
        """Writer thread: local file from the host buffers, then the mirror, then the old local files; then the
        snapshot's pinned buffers go back to the system at once (2026-11-15: they stayed cached until the NEXT save,
        i.e. a whole parameter + Adam copy on the host for the rest of the training: +28 GB of RSS for 4.8 M
        gaussians on pn_w2_02, ~6 KB per gaussian)."""
        try:
            self._write_checkpoint_files(host, copied, ckpt_path, step)
        finally:
            host.clear()   # the last references to the pinned tensors (save_checkpoint's frame has returned)
            _release_pinned_cache()

    def _write_checkpoint_files(self, host: dict, copied, ckpt_path: Path, step: int) -> None:
        """copied = the event of the snapshot's D2H copies, or None when `host` is the live (GPU) checkpoint dict
        written synchronously by save_checkpoint (no host room for a snapshot)."""
        if copied is not None:
            copied.synchronize()   # the D2H copies of the snapshot have landed
        for attempt in range(5):
            try:
                torch.save(host, ckpt_path)
                break
            except Exception as e:
                say(f"[ERROR] saving checkpoint on attempt {attempt + 1}", style="bold red")
                say(e)
                if attempt == 4:
                    self._save_error = e
                    return
                time.sleep(2 ** attempt)  # Exponential backoff
        if self._mirror is not None:
            self._mirror_install(ckpt_path, step, host if copied is not None else None)   # (a live GPU dict is no host buffer)
        if self.config.save_only_latest_checkpoint:
            # delete every other checkpoint in the checkpoint folder
            for f in self.checkpoint_dir.glob("*.ckpt"):
                if f != ckpt_path:
                    f.unlink()

    def _mirror_install(self, src: Path, step: int, host: dict = None) -> None:
        # src -> mirror/step-<step>.ckpt via a temp name, then drop older mirror checkpoints
        dst = self._mirror / f"step-{step:09d}.ckpt"
        tmp = self._mirror / f".step-{step:09d}.partial"
        if src != tmp:
            if host is not None and os.environ.get("MTGS_MIRROR_BF16") == "1":
                torch.save(self._bf16_moments(host), tmp)
            elif os.stat(src).st_dev == os.stat(self._mirror).st_dev:
                os.link(src, tmp)   # same filesystem: one inode, nothing written twice
            elif host is not None:
                torch.save(host, tmp)   # from the host buffers, not a read-back of the local file
            else:
                shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        for f in self._mirror.glob("step-*.ckpt"):
            if f != dst:
                f.unlink()

    def _preempt_save_and_exit(self, step: int) -> None:
        if self._writer is not None:
            self._writer.join()
        t0 = time.time()
        tmp = self._mirror / f".step-{step:09d}.partial"
        torch.save(self._ckpt_dict(step, completed=False), tmp)
        self._mirror_install(tmp, step)
        say(f"[preempt] saved step {step} to {self._mirror} in {time.time() - t0:.1f} s; exiting for requeue", style="bold yellow")
        os._exit(143)

    # MTGS_SYNC_DEBUG=<step>: report every host<->GPU synchronisation made during steps
    # <step> .. <step>+2 (each one drains the GPU queue while Python catches up).
    _sync_debug = int(os.environ["MTGS_SYNC_DEBUG"]) if os.environ.get("MTGS_SYNC_DEBUG") else None

    # MTGS_PROFILE_STEPS=a:b brackets steps [a, b) with cudaProfilerStart/Stop, for
    # `nsys profile --capture-range=cudaProfilerApi`.
    _prof = tuple(int(x) for x in os.environ["MTGS_PROFILE_STEPS"].split(":")) if os.environ.get("MTGS_PROFILE_STEPS") else None

    _loss_every = int(os.environ.get("MTGS_LOSS_LOG_EVERY", "1000"))

    def _install_nan_debug(self):
        """MTGS_DEBUG_NAN=1: log the loss dict and camera of the step whose gradient first goes non-finite.
        (pn_w2_02 2026-11-05: camera_optimizer.pose_adjustment of one image turned NaN at step ~4000 while every
        gaussian stayed finite; the loss table is not logged during training, so this hook names the term.)"""
        import math
        model = self.pipeline.model
        self._dbg = {"step": None, "loss": {}, "cam": {}}
        orig = self.pipeline.get_train_loss_dict

        def wrapped(step):
            model_outputs, loss_dict, metrics_dict = orig(step)
            self._dbg = {"step": step, "cam": dict(getattr(model, "cur_cam_metas", {}) or {}),
                         "loss": {k: float(v) for k, v in loss_dict.items()}}
            bad = {k: v for k, v in self._dbg["loss"].items() if not math.isfinite(v)}
            if bad:
                say(f"[nan-debug] step {step} NON-FINITE LOSS {bad} cam {self._dbg['cam']}", flush=True)
            return model_outputs, loss_dict, metrics_dict
        self.pipeline.get_train_loss_dict = wrapped

        def make_hook(name):
            def hook(grad):
                fin = torch.isfinite(grad)
                if not bool(fin.all()):
                    rows = (~fin.reshape(grad.shape[0], -1).all(1)).nonzero().flatten().tolist() if grad.dim() > 1 else []
                    say(f"[nan-debug] step {self._dbg['step']} {name} grad non-finite: {int((~fin).sum())} values, rows {rows[:8]} "
                          f"(of {grad.shape[0]}); loss {self._dbg['loss']}; cam {self._dbg['cam']}", flush=True)
                return grad
            return hook
        co = getattr(model, "camera_optimizer", None)
        if co is not None and hasattr(co, "pose_adjustment"):
            co.pose_adjustment.register_hook(make_hook("camera_optimizer.pose_adjustment"))
        for mname, gm in getattr(model, "gaussian_models", {}).items():
            gp = getattr(gm, "gauss_params", None)
            if gp is not None and "means" in gp:
                gp["means"].register_hook(make_hook(f"{mname}.means"))
        say("[nan-debug] hooks installed", flush=True)

    def train_iteration(self, step: int):
        if self._term:   # SIGTERM arrived during the previous step: its state is complete, save it and leave
            self._preempt_save_and_exit(step - 1)
        if self._prof is not None and step == self._prof[0]:
            torch.cuda.synchronize(); torch.cuda.profiler.start()
        if self._prof is not None and step == self._prof[1]:
            torch.cuda.synchronize(); torch.cuda.profiler.stop()
        if self._sync_debug is not None and step == self._sync_debug:
            import warnings
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode(1)
        out = super().train_iteration(step)
        # The config runs without an event writer and the console writer tracks no loss, so the
        # loss table is printed here (one GPU sync per MTGS_LOSS_LOG_EVERY steps; 0 = off).
        if self._loss_every and step % self._loss_every == 0:
            terms = " ".join(f"{k}={float(v):.4g}" for k, v in out[1].items())
            say(f"[loss] step {step} total={float(out[0]):.4g} {terms}", flush=True)
        if self._sync_debug is not None and step == self._sync_debug + 3:
            torch.cuda.set_sync_debug_mode(0)
        return out

    def setup(self, test_mode: Literal["test", "val", "inference"] = "val") -> None:
        """Setup the Trainer by calling other setup functions.

        Args:
            test_mode:
                'val': loads train/val datasets into memory
                'test': loads train/test datasets into memory
                'inference': does not load any dataset into memory
        """
        self.pipeline = self.config.pipeline.setup(
            device=self.device,
            test_mode=test_mode,
            world_size=self.world_size,
            local_rank=self.local_rank,
            grad_scaler=self.grad_scaler,
        )
        self.optimizers = self.setup_optimizers()

        # set up viewer if enabled
        viewer_log_path = self.base_dir / self.config.viewer.relative_log_filename
        self.viewer_state, banner_messages = None, None
        if self.config.is_viewer_enabled() and self.local_rank == 0:
            datapath = self.config.data
            if datapath is None:
                datapath = self.base_dir
            self.viewer_state = Viewer(
                self.config.viewer,
                log_filename=viewer_log_path,
                datapath=datapath,
                pipeline=self.pipeline,
                trainer=self,
                train_lock=self.train_lock,
                share=self.config.viewer.make_share_url,
            )
            banner_messages = self.viewer_state.viewer_info
        self._check_viewer_warnings()

        self._load_checkpoint()

        if os.environ.get("MTGS_DEBUG_NAN") == "1":   # 2026-11-05: find which image / loss term produces a non-finite gradient
            self._install_nan_debug()

        self.callbacks = self.pipeline.get_training_callbacks(
            TrainingCallbackAttributes(
                optimizers=self.optimizers, grad_scaler=self.grad_scaler, pipeline=self.pipeline, trainer=self
            )
        )

        # set up writers/profilers if enabled
        writer_log_path = self.base_dir / self.config.logging.relative_log_dir
        writer.setup_event_writer(
            self.config.is_wandb_enabled(),
            self.config.is_tensorboard_enabled(),
            self.config.is_comet_enabled(),
            log_dir=writer_log_path,
            experiment_name=self.config.experiment_name,
            project_name=self.config.project_name,
        )
        writer.setup_local_writer(
            self.config.logging, max_iter=self.config.max_num_iterations, banner_messages=banner_messages
        )
        writer.put_config(name="config", config_dict=dataclasses.asdict(self.config), step=0)
        profiler.setup_profiler(self.config.logging, writer_log_path)

    def setup_optimizers(self) -> CustomOptimizers:
        """Helper to set up the optimizers

        Returns:
            The optimizers object given the trainer config.
        """
        param_groups = self.pipeline.get_param_groups()
        optimizer_config = {}
        for key, value in param_groups.items():
            if key not in self.config.optimizers:    # in the format of {model_name}.{model_type}.{param_name}
                sub_key = key
                while '.' in sub_key:
                    sub_key = sub_key.split('.', maxsplit=1)[-1]
                    if sub_key in self.config.optimizers:
                        break

                assert sub_key in self.config.optimizers, f"Optimizer for {key} not found in config"
                optimizer_config[key] = self.config.optimizers[sub_key].copy()
            else:
                optimizer_config[key] = self.config.optimizers[key].copy()

        return CustomOptimizers(optimizer_config, param_groups)

    @check_main_thread
    def save_checkpoint(self, step: int) -> None:
        """Save the model and optimizers

        Args:
            step: number of steps in training for given checkpoint
        """
        if not self.checkpoint_dir.exists():
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # save the checkpoint
        ckpt_path: Path = self.checkpoint_dir / f"step-{step:09d}.ckpt"
        completed = self.training_state == "completed"
        if self._writer is not None:   # the previous save (local file and mirror) must be on disk first
            self._writer.join()
            self._writer = None
            _release_pinned_cache()
        if self._save_error is not None:
            raise self._save_error
        ckpt = self._ckpt_dict(step, completed)
        # The snapshot below is a whole parameter + optimizer copy in page-locked host memory (31 GB for pv_area0806 at
        # 210k steps). When the host cannot hold it (other trainings / users; 2026-12-02 kaitain: pv was killed by the
        # kernel OOM killer at its step-210000 save with 16 GB available), the checkpoint is written straight from the
        # GPU instead: torch.save copies one storage at a time to the host, so the extra host memory is the largest
        # single tensor; the training waits for the disk this once. MTGS_SAVE_HOST_RESERVE_GB (default 8) stays free.
        need = _snapshot_bytes(ckpt); avail = _host_bytes_available()
        reserve = float(os.environ.get("MTGS_SAVE_HOST_RESERVE_GB", 8)) * 2 ** 30
        if avail is not None and need + reserve > avail:
            say(f"[checkpoint] step {step}: the host snapshot needs {need / 2 ** 30:.1f} GB, {avail / 2 ** 30:.1f} GB available "
                f"(reserve {reserve / 2 ** 30:.0f} GB): writing from the GPU tensor by tensor (training waits)", style="bold yellow")
            t0 = time.time()
            self._write_checkpoint_files(ckpt, None, ckpt_path, step)
            del ckpt
            say(f"[checkpoint] step {step} written in {time.time() - t0:.1f} s")
            if self._save_error is not None:
                raise self._save_error
            return
        # one D2H pass into pinned host buffers; the writer thread waits on the event, not the training thread
        host = self._host_snapshot(ckpt)
        del ckpt
        copied = torch.cuda.Event()
        copied.record()
        self._writer = threading.Thread(target=self._write_checkpoint, args=(host, copied, ckpt_path, step), daemon=False)
        self._writer.start()
        if completed:   # the final file: the stages after training need it, nothing left to overlap with
            self._writer.join()
            self._writer = None
            _release_pinned_cache()
            if self._save_error is not None:
                raise self._save_error

    def _load_checkpoint(self) -> None:
        """Helper function to load pipeline and optimizer from prespecified checkpoint"""
        load_dir = self.config.load_dir
        load_checkpoint = self.config.load_checkpoint
        if load_dir is not None:
            load_step = self.config.load_step
            if load_step is None:
                say("Loading latest Nerfstudio checkpoint from load_dir...")
                # NOTE: this is specific to the checkpoint name format
                load_step = sorted(int(x[x.find("-") + 1 : x.find(".")]) for x in os.listdir(load_dir))[-1]
            load_path: Path = load_dir / f"step-{load_step:09d}.ckpt"
            assert load_path.exists(), f"Checkpoint {load_path} does not exist"
            loaded_state = load_ckpt(load_path)   # mmap: copied file -> GPU, no full host copy first
        elif load_checkpoint is not None:
            assert load_checkpoint.exists(), f"Checkpoint {load_checkpoint} does not exist"
            load_path = load_checkpoint
            loaded_state = load_ckpt(load_path)
        else:
            say("No Nerfstudio checkpoint to load, so training from scratch.")
            return
        # load the checkpoints for pipeline, optimizers, and gradient scalar
        self._start_step = loaded_state["step"] + 1
        self.pipeline.load_pipeline(loaded_state["pipeline"], loaded_state["step"])
        # VanillaGaussianSplattingModel.load_state_dict replaces every gauss_params Parameter object (new point
        # count), but the optimizers were built in setup() from the OLD objects: a resumed run stepped dead tensors
        # until the next densification re-linked them, and past stop_split_at never -- pn_v2_04 (2026-11-07,
        # resumed at step 60000) trained its gaussians for zero steps, loss flat for 60k steps. Rebuild the
        # optimizers from the live parameters before loading their state.
        self.optimizers = self.setup_optimizers()
        if "optimizers" in loaded_state:
            self.optimizers.load_optimizers(self._state_of_live_groups(loaded_state["optimizers"], self.optimizers.optimizers, "optimizer"))
        if "schedulers" in loaded_state and self.config.load_scheduler:
            self.optimizers.load_schedulers(self._state_of_live_groups(loaded_state["schedulers"], self.optimizers.schedulers, "scheduler"))
        if "scalers" in loaded_state:
            self.grad_scaler.load_state_dict(loaded_state["scalers"])
        say(f"Done loading Nerfstudio checkpoint from {load_path}")
        if os.environ.get("MTGS_RESUMED") == "1":
            # the run's config.yml must not keep pointing at the mirror checkpoint it resumed from: the render /
            # eval / export stages read config.yml and would look for that step in nerfstudio_models (pa_loc_0191,
            # 2026-10-30: eval died on step-45000 after training to 90002)
            self.config.load_dir = None
            self.config.load_step = None
            try:
                self.config.save_config()
            except Exception as e:   # never let bookkeeping stop a resumed run
                say(f"[resume] could not rewrite config.yml: {e}")
        if os.environ.get("MTGS_RESUMED") == "1":
            # nerfstudio trains range(start, start + max_num_iterations): shorten it so a resumed run ends at
            # the original final step instead of running a full schedule on top of the checkpoint
            total = self.config.max_num_iterations
            self.config.max_num_iterations = max(0, total - self._start_step)
            # nerfstudio's final save uses self.step, which the loop sets; a run resumed from its final checkpoint
            # runs no step at all, so without this the finished model was saved as step 0 (Civo v2_07, 2026-10-30)
            # and a later resume would have retrained the whole schedule on top of it
            self.step = self._start_step - 1
            say(f"[resume] step {self._start_step} of {total}: {self.config.max_num_iterations} steps left", style="bold yellow")
