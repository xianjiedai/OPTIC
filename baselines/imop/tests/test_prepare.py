"""prepare: the benchmark's training pairs are the pinned ones; labels and pairs of a small synthetic suite; the
pair table IMOP's dataset samples from."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import REPOSITORY
from imop_optic import prepare


@pytest.mark.parametrize("suite", (1, 2, 3))
def test_benchmark_training_pairs_have_the_pinned_digest(suite) -> None:
    document = json.loads((REPOSITORY / f"benchmarks/suite{suite}/training_pairs.json").read_text())
    assert prepare.pairs_digest(document) == prepare.SUITES[suite]["pairs_sha256"]


def write_clouds(path: Path, seed: int) -> None:
    """An episode with 3 keyframes (open, closed, open): instance 1 is carried next to instance 2."""
    rng = np.random.default_rng(seed)
    pcd, mask = [], []
    for held in ([0, 0, 0], [0, 0, 0.1], [0.5, 0, 0.05]):
        pcd.append(np.concatenate([rng.normal(held, 0.005, (20, 3)), rng.normal([0.52, 0, 0], 0.005, (20, 3)),
                                   rng.normal([2, 2, 0], 0.005, (20, 3))]))
        mask.append(np.repeat([1, 2, 3], 20))
    eef = np.stack([np.eye(4)] * 30)
    eef[:, :3, 3] = [0, 0, 0.02]
    np.savez(path, pcd=np.concatenate(pcd).astype(np.float32), rgb=np.zeros((180, 3), np.float32),
             normal=np.zeros((180, 3), np.float32), mask=np.concatenate(mask).astype(np.int16),
             offsets=np.array([0, 60, 120, 180]), frames=np.array([0, 10, 29]), poses=np.zeros((3, 7)),
             open=np.array([1.0, 0.0, 1.0]), pose0=np.zeros(7), names=np.array(["can", "basket", "box"]),
             eef_T_world=eef)


def test_prepare_a_small_suite(monkeypatch, tmp_path) -> None:
    n = 4
    data = tmp_path / "DATA"
    (data / "suite1/meta").mkdir(parents=True)
    rows = [{"episode_index": i, "split": "train" if i < n else "test"} for i in range(n + 1)]
    (data / "suite1/meta/scenes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    clouds = data / "baselines/imop/suite1"
    clouds.mkdir(parents=True)
    for e in range(n):
        write_clouds(clouds / f"episode_{e:06d}.npz", e)
    pairs = {"conditions": {rule: [{"target_episode": t, "supports": [(t + k) % n for k in offsets]}
                                   for t in reversed(range(n))]
                            for rule, offsets in (("match", (1, 2)), ("object", (3,)), ("location", (2, 1)))}}
    (tmp_path / "repo/benchmarks/suite1").mkdir(parents=True)
    (tmp_path / "repo/benchmarks/suite1/training_pairs.json").write_text(json.dumps(pairs))
    monkeypatch.setattr(prepare, "ROOT", tmp_path / "repo")
    monkeypatch.setitem(prepare.SUITES, 1, {"train_episodes": n, "keyframes": 3, "pairs_sha256": prepare.pairs_digest(pairs)})
    receipt = prepare.prepare(1, data, clouds, tmp_path / "out", workers=2)
    assert receipt["episodes"] == n and receipt["grasped"] == [("can", n)]
    episodes = json.loads((tmp_path / "out/episodes.json").read_text())
    assert [e["key_ids"] for e in episodes] == [[1, 2, 2]] * n
    doc = json.loads((tmp_path / "out/pairs.json").read_text())["conditions"]
    assert list(doc["match"]) == ["3", "2", "1", "0"] and doc["location"]["0"] == [2, 1]   # the file's order
    from imop_optic.dataset import build_pairs
    table, stats = build_pairs(tmp_path / "out", ["location"])
    assert stats["location"] == {"support_pairs": 2 * n, "equal_keyframes": 2 * n, "targets": n}
    assert list(table["location"]) == [3, 2, 1, 0] and table["location"][0] == {0: [(2, 0), (1, 0)], 10: [(2, 10), (1, 10)]}
    with pytest.raises(ValueError):   # a modified pairs file is refused
        monkeypatch.setitem(prepare.SUITES, 1, {"train_episodes": n, "keyframes": 3, "pairs_sha256": "0" * 64})
        prepare.prepare(1, data, clouds, tmp_path / "out2", workers=2)
