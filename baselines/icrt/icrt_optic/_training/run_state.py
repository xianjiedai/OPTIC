"""Complete, atomic checkpoints at optimizer boundaries for the independent trainer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random


def capture_rng(device=None):
    import numpy as np
    import torch

    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device is not None else None,
    }


def restore_rng(state, device=None):
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        if device is None:
            raise ValueError("CUDA RNG checkpoint requires its rank device")
        torch.cuda.set_rng_state(state["cuda"], device)


def _sync_parent(path: Path):
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: str | Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, path)
    _sync_parent(path)


CHECKPOINT_SCHEMA = "icrt_v2_complete_checkpoint_v1"


def validate_checkpoint_payload(payload):
    """A complete training checkpoint, as the evaluation loads it."""
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported ICRT checkpoint schema")
    for key in ("model", "binding", "progress"):
        if key not in payload:
            raise ValueError(f"Checkpoint missing {key}")
    if "model_config" not in payload["binding"]:
        raise ValueError("Checkpoint has no architecture binding")
    return payload


def save_checkpoint(path, *, model, optimizer, binding, progress, rng_by_rank):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    core = model.module if hasattr(model, "module") else model
    payload = {
        "schema": CHECKPOINT_SCHEMA, "binding": binding,
        "progress": progress,
        "model": torch.nn.Module.state_dict(core),
        "optimizer": optimizer.state_dict(), "rng_by_rank": rng_by_rank,
    }
    if len(rng_by_rank) != binding["world_size"]:
        raise ValueError("Checkpoint must include every rank's RNG state")
    import io
    with io.BytesIO() as buffer:
        torch.save(payload, buffer)
        size = buffer.tell()
        buffer.seek(0)
        if partial.exists():
            raise FileExistsError(f"Preserve existing partial checkpoint: {partial}")
        try:
            with partial.open("xb") as stream:
                import shutil
                shutil.copyfileobj(buffer, stream, length=8*1024**2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(partial, path)
            _sync_parent(path)
        except BaseException:
            if partial.exists():
                partial.unlink()
            raise
    return size


def load_checkpoint(path, *, model, optimizer, binding, rank, device=None):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not all(key in payload for key in ("optimizer", "rng_by_rank")):
        raise ValueError("Training resume requires a complete optimizer and RNG checkpoint")
    if payload.get("schema") != CHECKPOINT_SCHEMA or payload["binding"] != binding:
        raise ValueError("Checkpoint immutable binding differs; changing GPU count is a new run")
    if len(payload["rng_by_rank"]) != binding["world_size"]:
        raise ValueError("Incomplete rank RNG checkpoint")
    core = model.module if hasattr(model, "module") else model
    core.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    restore_rng(payload["rng_by_rank"][rank], device)
    return payload["progress"]


def publish_checkpoint_alias(source, destination):
    """Keep milestones by hard link; atomic latest replacements preserve snapshots."""
    source, destination = Path(source), Path(destination)
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        partial.unlink()
    os.link(source, partial)
    os.replace(partial, destination)
    _sync_parent(destination)


def require_fresh_run(output_dir, *, rank, distributed=None):
    """Rank0 decides before publication; other ranks may see its new binding."""
    output_dir = Path(output_dir)
    conflict = [None]
    if rank == 0:
        conflict[0] = (output_dir / "latest.pt").exists() or (output_dir / "binding.json").exists()
    if distributed is not None:
        distributed.broadcast_object_list(conflict, src=0)
    if conflict[0] is not False:
        raise FileExistsError("Existing run requires explicit complete-checkpoint resume or a new output directory")
