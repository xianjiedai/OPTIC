"""Train BPP on OPTIC with BPP's own TrainPolicyWorkspace (third_party/behavior_prompting).

Two substitutions, both at import time, keep BPP's training loop unchanged:
  * BatchedByTaskDataset -> bpp_optic.dataset.ExplicitPairBatchedDataset (prompts from the benchmark's pairs)
  * behavior_prompting...utils.load_env -> a stub: it imports LIBERO and the drawing simulator at module level,
    while OPTIC training runs no in-loop rollouts (training.rollout_every=-1)

Under `accelerate launch --num_processes N` (several GPUs per model, scripts/train.sh NPROC) the configured batch
stays the global batch: each process takes 1/N of the batch and of the prompts per batch, and the LR is divided
by N because BPP's workspace multiplies it by N. So N GPUs train the same schedule as one (same samples per
optimizer step, same step count, same LR), only the blocks of a step are spread over the GPUs.

Usage: python -m bpp_optic.train task=optic_suite1 task.condition=object task.data_root=DIR hydra.run.dir=OUT
           [training.num_epochs=N training.max_train_steps=N ...]   (any BPP/Hydra override)
"""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import types


def _stub_load_env() -> None:
    name = "behavior_prompting.train_network.utils.load_env"

    def unavailable(*args, **kwargs):
        raise RuntimeError("bpp_optic trains without in-loop simulator rollouts; keep training.rollout_every=-1")

    module = types.ModuleType(name)
    module.load_env_runner = module.env_rollout = unavailable
    sys.modules[name] = module


# Characters that the longest AF_UNIX socket path of a training process adds to TMPDIR: torch_shm_manager's
# "/torch-shm-dir-XXXXXX/manager.sock" (34); multiprocessing's "/pymp-XXXXXXXX/listener-XXXXXXXX" is 32.
SOCKET_SUFFIX = 34


def _can_hold_sockets(tmpdir: str) -> bool:
    """True if a socket with the longest path that training creates under ``tmpdir`` binds there.

    The probe has the full length (``tmpdir`` + SOCKET_SUFFIX characters, in a ``pymp-`` directory as multiprocessing
    makes it), so it fails both on a filesystem without Unix sockets and on a TMPDIR too long for sun_path
    (108 bytes on Linux, 104 on macOS).
    """
    try:
        probe_dir = tempfile.mkdtemp(prefix="pymp-", dir=tmpdir)
    except OSError:
        return False
    try:
        name = "s" * (SOCKET_SUFFIX - 2 - len(os.path.basename(probe_dir)))
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(os.path.join(probe_dir, name))
        return True
    except OSError:
        return False
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


def _local_ipc_tmpdir() -> None:
    """Point TMPDIR at a short local directory for this process when the current one cannot hold its Unix sockets.

    DataLoader workers hand batches to the trainer through AF_UNIX sockets created under TMPDIR (Python's
    resource sharer for torch's file_descriptor strategy, torch_shm_manager for file_system). On some network
    filesystems bind() fails with ENOTSUP, and under a long TMPDIR the path exceeds sun_path ("AF_UNIX path
    too long"): either way the trainer hangs at step 0 or errors out. The directory made here holds only those
    sockets, empty while training runs, and is removed at exit.
    """
    if _can_hold_sockets(tempfile.gettempdir()):
        return
    for root in ("/dev/shm", "/tmp"):
        try:
            local = tempfile.mkdtemp(prefix="bpp-ipc-", dir=root)
        except OSError:
            continue
        if _can_hold_sockets(local):
            atexit.register(shutil.rmtree, local, ignore_errors=True)
            os.environ["TMPDIR"] = tempfile.tempdir = local
            return
        shutil.rmtree(local, ignore_errors=True)
    print(f"bpp_optic.train: TMPDIR {tempfile.gettempdir()} cannot hold Unix sockets and neither /dev/shm nor /tmp "
          "can; DataLoader workers may fail. Set BPP_TMPDIR to a short local directory.", file=sys.stderr)


def _split_global_batch(cfg) -> None:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return
    batch, prompts = int(cfg.dataloader.batch_size), int(cfg.task.dataset.prompts_per_batch)
    if batch % world or prompts % world:
        raise ValueError(f"batch {batch} and prompts per batch {prompts} must split over {world} processes")
    cfg.dataloader.batch_size, cfg.task.dataset.prompts_per_batch = batch // world, prompts // world
    for key in ("lr", "obs_encoder_lr"):
        if key in cfg.optimizer:
            cfg.optimizer[key] = cfg.optimizer[key] / world  # the workspace scales it back by num_processes


def main() -> None:
    os.environ.setdefault("WANDB_MODE", "offline")
    _local_ipc_tmpdir()
    _stub_load_env()
    import hydra
    from omegaconf import OmegaConf
    import behavior_prompting.train_network as bpp_train
    import behavior_prompting.train_network.workspace.train_policy_workspace as workspace_module
    from bpp_optic.dataset import ExplicitPairBatchedDataset

    workspace_module.BatchedByTaskDataset = ExplicitPairBatchedDataset
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    bpp_config = Path(bpp_train.__file__).resolve().parent / "config"
    sys.argv.append(f"hydra.searchpath=[file://{bpp_config}]")

    @hydra.main(version_base="1.2", config_path=str(Path(__file__).resolve().parent / "config"),
                config_name="optic_policy_dunetp")
    def run(cfg):
        OmegaConf.resolve(cfg)
        _split_global_batch(cfg)
        if cfg.training.rollout_every != -1:
            raise ValueError("OPTIC training has no in-loop rollouts; keep training.rollout_every=-1")
        workspace = hydra.utils.get_class(cfg._target_)(cfg)
        workspace.run()

    run()


if __name__ == "__main__":
    main()
