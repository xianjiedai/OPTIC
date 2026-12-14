"""Test setup: the adapter (contextflow_optic) and OPTIC's protocol client (src) on the path, and a small synthetic
OPTIC suite (LeRobot layout written by the lerobot version ContextFlow pins, meta/scenes.jsonl, training pairs).
Run in the ContextFlow environment; JAX runs on the CPU."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]  # baselines/contextflow
REPOSITORY = ROOT.parents[1]  # OPTIC
sys.path[:0] = [str(ROOT), str(REPOSITORY / "src")]

SUITE = 3  # the synthetic suite stands in for Suite 3
TRAIN = 12
TEST = 2
FEATURES = {
    "image": {"dtype": "image", "shape": (32, 32, 3), "names": ["height", "width", "channel"]},
    "wrist_image": {"dtype": "image", "shape": (32, 32, 3), "names": ["height", "width", "channel"]},
    "state": {"dtype": "float32", "shape": (8,), "names": None},
    "actions": {"dtype": "float32", "shape": (7,), "names": None},
}


def write_suite(root: Path) -> None:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    rng = np.random.default_rng(3)
    dataset = LeRobotDataset.create(repo_id="local/fake", fps=10, root=root, features=FEATURES, use_videos=False)
    for _ in range(TRAIN + TEST):
        for _ in range(int(rng.integers(10, 15))):
            dataset.add_frame({
                "image": rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
                "wrist_image": rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
                "state": rng.normal(size=8).astype(np.float32),
                "actions": rng.uniform(-1, 1, size=7).astype(np.float32),
            })
        dataset.save_episode(task="do the same as the demonstration", encode_videos=False)
    dataset.consolidate(run_compute_stats=False)
    colours = ("red", "green", "blue")
    scenes = [{"episode_index": i, "split": "train" if i < TRAIN else "test", "role": "train" if i < TRAIN else "target",
               "instruction": f"insert the plug into the {colours[i % 3]} socket"} for i in range(TRAIN + TEST)]
    (root / "meta/scenes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scenes))


@pytest.fixture(scope="session")
def fake(tmp_path_factory):
    """(data directory, benchmarks directory) of the synthetic suite."""
    base = tmp_path_factory.mktemp("optic")
    data = base / "DATA" / f"suite{SUITE}"
    write_suite(data)
    pairs = {"rule": "pass p pairs each Train target with supports[p % K]", "conditions": {
        rule: [{"target_episode": t, "supports": [(t + k) % TRAIN for k in offsets]} for t in range(TRAIN)]
        for rule, offsets in (("match", (3, 6)), ("object", (1, 4)), ("location", (2, 5, 7)))}}
    benchmarks = base / "benchmarks"
    (benchmarks / f"suite{SUITE}").mkdir(parents=True)
    (benchmarks / f"suite{SUITE}/training_pairs.json").write_text(json.dumps(pairs))
    return data, benchmarks


@pytest.fixture()
def suite_files(fake, monkeypatch):
    from contextflow_optic import suites

    monkeypatch.setattr(suites, "BENCHMARKS", fake[1])
    monkeypatch.setattr(suites, "REPOSITORY", fake[1].parent)
    return fake[0]
