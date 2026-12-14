"""The OPTIC training configuration: the released ``ContextFlow`` config with OPTIC data.

Model, freeze filter, optimizer, batch size, seed and the pi0_base initialization are taken from the released config
unchanged. Changed: data (OPTIC's training episodes and training pairs, the model's text), 35,000 steps, and the
cosine decay length set to the number of steps (the released default decays over 30,000). Runs shorter than the
1,000 warm-up steps (smoke tests) warm up for a tenth of the run.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

from openpi.training import config as _config

from contextflow_optic.data_config import OpticIncontextDataConfig

RELEASED_CONFIG = "ContextFlow"
DEFAULT_STEPS = 35_000
DEFAULT_WORKERS = 8


def config_name(suite: int, model: str) -> str:
    return f"optic_s{suite}_{model}"


def make(
    *,
    suite: int,
    model: str,
    text: str,
    data_dir: str | Path | None,
    run_dir: str | Path,
    exp_name: str,
    num_train_steps: int = DEFAULT_STEPS,
    batch_size: int | None = None,
    fsdp_devices: int = 1,
    num_workers: int = DEFAULT_WORKERS,
    pi0_base: str | None = None,
    wandb_enabled: bool = False,
    resume: bool = False,
    overwrite: bool = False,
) -> _config.TrainConfig:
    base = _config.get_config(RELEASED_CONFIG)
    run_dir = Path(run_dir).resolve()
    data = OpticIncontextDataConfig(
        repo_id=f"optic/suite{suite}",
        base_config=_config.DataConfig(local_files_only=True, prompt_from_task=False),
        suite=suite,
        model=model,
        text=text,
        data_dir=str(Path(data_dir).resolve()) if data_dir else "",
        sample_frames=base.data.sample_frames,
        sample_actions=base.data.sample_actions,
    )
    weight_loader = base.weight_loader
    if pi0_base is not None:
        weight_loader = dataclasses.replace(weight_loader, params_path=str(pi0_base))
    return dataclasses.replace(
        base,
        name=config_name(suite, model),
        exp_name=exp_name,
        project_name="optic-contextflow",
        data=data,
        weight_loader=weight_loader,
        num_train_steps=num_train_steps,
        lr_schedule=lr_schedule(base.lr_schedule, num_train_steps),
        batch_size=batch_size or base.batch_size,
        fsdp_devices=fsdp_devices,
        num_workers=num_workers,
        assets_base_dir=str(run_dir / "assets"),
        checkpoint_base_dir=str(run_dir / "checkpoints"),
        assets_repo_override=None,
        save_interval=5_000,
        keep_period=5_000,
        wandb_enabled=wandb_enabled,
        resume=resume,
        overwrite=overwrite,
    )


def lr_schedule(released, num_train_steps: int):
    """Decay over the whole run. Short smoke runs (no longer than the warm-up) warm up for a tenth of the run."""
    warmup = released.warmup_steps
    if num_train_steps <= warmup:
        warmup = max(1, num_train_steps // 10)
    return dataclasses.replace(released, warmup_steps=warmup, decay_steps=num_train_steps)


def norm_stats_dir(config: _config.TrainConfig) -> Path:
    return Path(config.assets_dirs) / config.data.repo_id
