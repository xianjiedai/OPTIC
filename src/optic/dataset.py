"""Episode files of the OPTIC dataset: one LeRobot v2.1 dataset per suite (DATA/suiteN)."""
from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK = 1000


def episode_path(data: Path, episode: int, sha256: str | None = None) -> Path:
    """The parquet file of an episode in a suite directory; with sha256, its digest is checked."""
    path = Path(data) / f"data/chunk-{episode // CHUNK:03d}/episode_{episode:06d}.parquet"
    if sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Episode digest differs: {path}")
    return path.resolve()
