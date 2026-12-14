"""Test setup: the adapter (bpp_optic), BPP (third_party/behavior_prompting) and OPTIC's protocol client (src) on the
path, and a small OPTIC-layout dataset with its training pairs."""
from __future__ import annotations

from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]  # baselines/bpp
REPOSITORY = ROOT.parents[1]  # OPTIC
sys.path[:0] = [str(ROOT), str(REPOSITORY / "third_party/behavior_prompting"), str(REPOSITORY / "src")]

SUITE = 1  # the small dataset stands in for Suite 1 (it has a two-demonstration model)
LENGTHS = (90, 84, 96, 90, 88, 92)  # training episodes; 540 frames, enough for every check of bpp_optic.check
TEST_LENGTHS = (60,)


def image(episode: int, step: int, camera: int) -> bytes:
    from PIL import Image
    y, x = np.mgrid[0:256, 0:256]
    frame = np.stack([(x + 3 * step) % 256, (y + 17 * episode) % 256, np.full_like(x, 40 * camera + step % 7)], -1)
    stream = BytesIO()
    Image.fromarray(frame.astype(np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


def write_episode(path: Path, episode: int, length: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(episode)
    state = np.concatenate([rng.uniform([-0.3, -0.2, 0.9], [0.1, 0.2, 1.2], (length, 3)),
                            np.array([3.0, 0.1, -0.1]) + rng.normal(0, 0.05, (length, 3)),
                            rng.uniform(0, 0.04, (length, 2))], axis=1).astype(np.float32)
    actions = np.concatenate([rng.uniform(-1, 1, (length, 6)), rng.choice([-1.0, 1.0], (length, 1))],
                             axis=1).astype(np.float32)
    table = pa.table({
        "image": [{"bytes": image(episode, t, 0), "path": None} for t in range(length)],
        "wrist_image": [{"bytes": image(episode, t, 1), "path": None} for t in range(length)],
        "state": list(state), "actions": list(actions), "frame_index": np.arange(length),
        "episode_index": np.full(length, episode), "timestamp": np.arange(length, dtype=np.float32) / 10})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def digest(document: dict) -> str:
    return hashlib.sha256(json.dumps(document["conditions"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture(scope="session")
def optic_data(tmp_path_factory):
    """DATA (suite1: LeRobot v2.1 layout, meta/scenes.jsonl with the split) and a repository root with
    benchmarks/suite1/training_pairs.json and training_pairs_two_demo.json, in the public key names."""
    root = tmp_path_factory.mktemp("optic")
    data, repository = root / "DATA", root / "repo"
    directory = data / f"suite{SUITE}"
    info = {"codebase_version": "v2.1", "chunks_size": 1000, "fps": 10,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"}
    (directory / "meta").mkdir(parents=True)
    (directory / "meta/info.json").write_text(json.dumps(info))
    lengths = LENGTHS + TEST_LENGTHS
    scenes = [{"episode_index": i, "split": "train" if i < len(LENGTHS) else "test",
               "role": "train" if i < len(LENGTHS) else "test"} for i in range(len(lengths))]
    (directory / "meta/scenes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in reversed(scenes)))
    for i, length in enumerate(lengths):
        write_episode(directory / info["data_path"].format(episode_chunk=0, episode_index=i), i, length)
    n = len(LENGTHS)
    pairs = {"rule": "pass p pairs each Train target with supports[p % K]",
             "conditions": {rule: [{"target_episode": t, "supports": [(t + k) % n for k in offsets]} for t in range(n)]
                            for rule, offsets in (("match", (1, 2)), ("object", (3,)), ("location", (2, 4, 5)))}}
    two_demo = {"rule": "pass p prompts each Train target with pairs[p]", "left_out": [],
                "conditions": {"two_demo": [{"target_episode": t,
                                             "pairs": [[(t + 1 + p % 2) % n, (t + 3 + p % 3) % n] for p in range(20)],
                                             "types": ["share_object", "share_location", "share_both", "share_object"]
                                             * 5} for t in range(n)]}}
    (repository / f"benchmarks/suite{SUITE}").mkdir(parents=True)
    (repository / f"benchmarks/suite{SUITE}/training_pairs.json").write_text(json.dumps(pairs))
    (repository / f"benchmarks/suite{SUITE}/training_pairs_two_demo.json").write_text(json.dumps(two_demo))
    return {"data": data, "repository": repository, "pairs": pairs, "two_demo": two_demo, "suite": SUITE,
            "lengths": LENGTHS, "root": root}


@pytest.fixture
def small_suite(optic_data, monkeypatch):
    """bpp_optic.convert and build_two_demo_pairs pointed at the small dataset (episode count, pinned digests)."""
    from bpp_optic import build_two_demo_pairs, convert
    suite = optic_data["suite"]
    monkeypatch.setitem(convert.SUITES, suite, {"train_episodes": len(optic_data["lengths"]),
                                                "pairs": f"benchmarks/suite{suite}/training_pairs.json",
                                                "pairs_sha256": digest(optic_data["pairs"])})
    two_demo = f"benchmarks/suite{suite}/training_pairs_two_demo.json"
    monkeypatch.setitem(build_two_demo_pairs.TWO_DEMO, suite, (two_demo, digest(optic_data["two_demo"])))
    return optic_data


@pytest.fixture
def converted(small_suite, tmp_path_factory):
    """python -m bpp_optic.convert of the small dataset (once per test session)."""
    output = small_suite["root"] / "converted"
    if not (output / "receipt.json").exists():
        from bpp_optic.convert import convert
        convert(small_suite["suite"], small_suite["data"], small_suite["repository"], output, None, workers=2)
    return output
