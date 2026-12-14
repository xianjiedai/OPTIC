"""Normalization statistics from the training episodes only.

Every training frame counts once (not once per pair, not once per 50-step chunk), and no test episode enters. Mean
and standard deviation are what ContextFlow uses; q01/q99 are exact quantiles. Statistics are padded to the model's
32 dimensions with zeros, as in the released LIBERO statistics, so padded dimensions stay zero after normalization.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from openpi.shared import normalize


def episode_parquet(root: Path, episode: int) -> Path:
    info = json.loads((root / "meta/info.json").read_text())
    relative = info["data_path"].format(episode_chunk=episode // int(info["chunks_size"]), episode_index=episode)
    return root / relative


def read_columns(root: Path, episodes: list[int], columns=("state", "actions")) -> dict[str, np.ndarray]:
    values = {c: [] for c in columns}
    for episode in episodes:
        table = pq.read_table(episode_parquet(root, episode), columns=[*columns, "episode_index"])
        if set(table.column("episode_index").to_pylist()) != {episode}:
            raise ValueError(f"{episode_parquet(root, episode)} does not hold only episode {episode}")
        for c in columns:
            values[c].append(np.asarray(table.column(c).to_pylist(), dtype=np.float64))
    return {c: np.concatenate(v) for c, v in values.items()}


def stats(values: np.ndarray, dim: int) -> normalize.NormStats:
    pad = dim - values.shape[1]
    if pad < 0:
        raise ValueError(f"{values.shape[1]} dimensions do not fit in {dim}")

    def padded(x):
        return np.concatenate([x, np.zeros(pad)]).astype(np.float32)

    return normalize.NormStats(
        mean=padded(values.mean(0)),
        std=padded(values.std(0)),
        q01=padded(np.quantile(values, 0.01, axis=0)),
        q99=padded(np.quantile(values, 0.99, axis=0)),
    )


def compute(root: Path, episodes: list[int], dim: int = 32) -> tuple[dict[str, normalize.NormStats], dict]:
    columns = read_columns(Path(root), episodes)
    result = {key: stats(columns[key], dim) for key in ("state", "actions")}
    receipt = {"episodes": len(episodes), "frames": int(len(columns["state"])),
               "rule": "each training frame once; mean/std; exact q01/q99; zero padding to %d" % dim}
    return result, receipt


def write(directory: Path, norm_stats: dict[str, normalize.NormStats], receipt: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    normalize.save(directory, norm_stats)
    (directory / "norm_stats_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def load_from_checkpoint(checkpoint: Path) -> dict[str, normalize.NormStats]:
    """The statistics a checkpoint was trained with (the one norm_stats.json under <checkpoint>/assets)."""
    found = sorted(Path(checkpoint).glob("assets/**/norm_stats.json"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one norm_stats.json under {checkpoint}/assets, found {len(found)}")
    return normalize.load(found[0].parent)
