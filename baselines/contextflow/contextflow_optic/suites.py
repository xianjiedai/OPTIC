"""OPTIC suites as ContextFlow sees them: the data directory, the training episodes, the text of each episode.

``data`` arguments are a suite's directory of the OPTIC dataset, for example ``DATA/suite3``: one LeRobot v2.1
dataset with every episode, training episodes first (``split`` "train" in ``meta/scenes.jsonl``).
"""
from __future__ import annotations

import json
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]  # the OPTIC checkout
BENCHMARKS = REPOSITORY / "benchmarks"
SUITES = (1, 2, 3)
MODELS = ("match", "object", "location", "unified")
TEXTS = ("fixed", "description")
FIXED_TEXT = "do the same as the demonstration"  # the LeRobot task of every OPTIC episode
DEFAULT_TEXT = {"match": "fixed", "object": "fixed", "location": "fixed", "unified": "description"}
REPLAN = {1: 20, 2: 10, 3: 10}  # steps between two plans in the paper's evaluation


def pairs_path(suite: int) -> Path:
    return BENCHMARKS / f"suite{suite}" / "training_pairs.json"


def scenes(data: str | Path) -> list[dict]:
    path = Path(data) / "meta/scenes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_episodes(data: str | Path) -> list[int]:
    """The training episodes (split "train"), which OPTIC numbers 0..N-1."""
    episodes = sorted(int(row["episode_index"]) for row in scenes(data) if row["split"] == "train")
    if episodes != list(range(len(episodes))):
        raise ValueError(f"{data}: the training episodes must be episodes 0..{len(episodes) - 1}")
    return episodes


def instructions(data: str | Path) -> dict[int, str]:
    """Episode -> the instruction describing its scene (meta/scenes.jsonl)."""
    return {int(row["episode_index"]): row["instruction"] for row in scenes(data)}


def texts(data: str | Path, text: str) -> dict[int, str]:
    """Episode -> the text a sample of that target gets: the fixed sentence, or the episode's instruction."""
    if text == "fixed":
        return {episode: FIXED_TEXT for episode in instructions(data)}
    if text == "description":
        return instructions(data)
    raise ValueError(f"text must be one of {TEXTS}, not {text!r}")
