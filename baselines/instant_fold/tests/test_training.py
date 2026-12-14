"""CPU end to end without the simulator: synthetic rendered episodes -> training store -> a few updates of the real
model (randomly initialised encoder) -> a policy query; the unified model's rule token."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
UPSTREAM = REPOSITORY / "third_party/instant_fold"
N = 6


def fake_renders(root: Path) -> None:
    """Render files of N episodes: random images, an end-effector path with a 90-degree turn, one grasp."""
    from scipy.spatial.transform import Rotation
    from ifold_optic import common
    rng = np.random.default_rng(0)
    cam_pos = np.array([0.6, 0.0, 1.45])
    f = np.array([-0.6, 0, -0.5]) / np.linalg.norm([-0.6, 0, -0.5])
    x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x)
    cam_mat = np.stack([x, np.cross(x, f), -f], 1)
    root.mkdir(parents=True)
    for e in range(N):
        T = 40 + e
        s = np.linspace(0, 1, T)
        pos = np.stack([-0.1 + 0.2 * s, 0.1 * np.sin(3 * s + e), 1.0 + 0.1 * np.cos(2 * s)], 1)
        yaw = np.where(s > 0.5, np.pi / 2, 0) * np.clip((s - 0.4) * 5, 0, 1)
        R = Rotation.from_euler("xyz", np.stack([np.full(T, np.pi), np.zeros(T), yaw], 1)).as_matrix()
        act = np.zeros((T, 7), np.float32); act[:, 6] = -1; act[T // 3: 2 * T // 3, 6] = 1
        st = np.concatenate([pos, Rotation.from_matrix(R).as_rotvec(), np.zeros((T, 2))], 1).astype(np.float32)
        keep, kfs = common.kept_frames_from_record(st, act)
        E = np.tile(np.eye(4), (T, 1, 1)); E[:, :3, :3] = R; E[:, :3, 3] = pos
        n = len(keep)
        mask = np.zeros((n, 256, 256), bool); mask[:, 100:160, 90:170] = True
        np.savez_compressed(root / f"episode_{e:06d}.npz", rgb=rng.integers(0, 255, (n, 256, 256, 3), dtype=np.uint8),
                            depth=(rng.random((n, 256, 256)) * 0.5 + 0.8).astype(np.float16), mask=mask,
                            frames=np.array(keep), keyframes=np.array(kfs), eef_T_world=E, state_replayed=st,
                            state_recorded=st, actions=act, cam_fovy=45.0, cam_pos=cam_pos, cam_mat=cam_mat)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from ifold_optic import convert
    root = tmp_path_factory.mktemp("ifold")
    fake_renders(root / "renders/suite1")
    pairs = {"conditions": {c: [{"target_episode": t, "supports": [(t + 1) % N, (t + 2) % N]} for t in range(N)]
                            for c in convert.CONDITIONS}}
    (root / "repo/benchmarks/suite1").mkdir(parents=True)
    (root / "repo/benchmarks/suite1/training_pairs.json").write_text(json.dumps(pairs))
    original = dict(convert.SUITES[1])
    convert.SUITES[1].update(train_episodes=N, pairs_sha256=convert.pairs_digest(pairs))
    try:
        convert.convert(1, root / "renders/suite1", root / "store/suite1", workers=2, repository=root / "repo")
    finally:
        convert.SUITES[1].clear(); convert.SUITES[1].update(original)
    return root


@pytest.fixture(scope="module")
def encoder(store):
    """A released-encoder file with random weights (the real one is downloaded by ifold_optic.encoder)."""
    import torch
    from ifold_optic.model import build_model
    torch.manual_seed(0)
    policy, _ = build_model(UPSTREAM, device="cpu")
    path = store / "encoder.pth"
    torch.save({"feature_projection": policy.encoder.feature_projection.state_dict(),
                "merged_dino_state_dict": policy.encoder.semantic_field.feature_extractor.model.state_dict(),
                "epoch": 0}, path)
    return path


def train(store: Path, encoder: Path, condition: str, out: Path, updates: int, monkeypatch, *extra: str) -> None:
    from ifold_optic import train as trainer
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(store / "store/suite1"), "--condition", condition,
                                      "--out", str(out), "--code", str(UPSTREAM), "--encoder", str(encoder),
                                      "--epochs", "2", "--log-every", "1", "--batch-size", "4", "--workers", "0",
                                      "--max-updates", str(updates), "--device", "cpu", *extra])
    trainer.main()


def test_store(store) -> None:
    receipt = json.loads((store / "store/suite1/receipt.json").read_text())
    assert receipt["episodes"] == N and receipt["paired_targets"] == {"match": N, "object": N, "location": N}
    norm = json.loads((store / "store/suite1/norm_stats.json").read_text())
    assert all(v > 0 for v in norm["traj_max"]) and all(v > 0 for v in norm["keypose_max"])


def test_train_query_and_seed_guard(store, encoder, monkeypatch) -> None:
    import torch
    from ifold_optic.convert import episode_arrays
    from ifold_optic.dataset import ExplicitPairDataset
    from ifold_optic.policy_server import IFoldPolicy, demo_from_npz
    run = store / "run_object"
    train(store, encoder, "object", run, 3, monkeypatch)
    log = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]
    assert np.isfinite(log[-1]["loss"]) and log[-1]["step"] == 3
    config = json.loads((run / "config.json").read_text())["training"]
    assert config["seed"] == 0 and len(config["starts"]) == 1 and set(config["code_commit"]) == {"git", "dirty"}
    with pytest.raises(ValueError, match="seed"):
        train(store, encoder, "object", run, 3, monkeypatch, "--seed", "1")
    dataset = ExplicitPairDataset(store / "store/suite1", "object")
    sample = dataset[len(dataset) + 2]  # epoch 1: the second support of the bank
    assert sample["support"] == (sample["target"] + 2) % N
    policy = IFoldPolicy(UPSTREAM, run, sorted(run.glob("ema_epoch*.pt"))[-1], device="cpu")
    demo = demo_from_npz(store / "renders/suite1/episode_000001.npz")
    with np.load(store / "renders/suite1/episode_000000.npz") as z:
        e = episode_arrays(z)
    torch.manual_seed(0)
    keypose, trajectory = policy.query(demo, e["rgb"][3], e["depth"][3].astype(np.float32), e["mask"][3],
                                       e["states"][3])
    assert trajectory.shape == (4, 10) and np.isfinite(trajectory).all() and keypose.shape == (10,)


def test_unified_rule_token(store, encoder, monkeypatch) -> None:
    import torch
    from ifold_optic.convert import episode_arrays
    from ifold_optic.dataset import ExplicitPairDataset
    from ifold_optic.policy_server import IFoldPolicy, demo_from_npz
    unified = ExplicitPairDataset(store / "store/suite1", "unified")
    assert len(unified) == 2 * N and {int(unified[i]["mode"]) for i in range(len(unified))} == {0, 1}
    run = store / "run_unified"
    train(store, encoder, "unified", run, 5, monkeypatch)  # epoch 0 has lr 0 (warmup), epoch 1 moves the weights
    latest = torch.load(run / "latest.pt", weights_only=False)["model"]["mode_embed.weight"]
    assert latest.abs().sum() > 0, "mode token received no gradient"
    policy = IFoldPolicy(UPSTREAM, run, sorted(run.glob("ema_epoch*.pt"))[-1], device="cpu")
    assert policy.unified
    policy.model.mode_embed.weight.data = torch.randn_like(policy.model.mode_embed.weight)
    demo = demo_from_npz(store / "renders/suite1/episode_000001.npz")
    with np.load(store / "renders/suite1/episode_000000.npz") as z:
        e = episode_arrays(z)
    outputs = []
    for mode in (0, 1):
        torch.manual_seed(0)
        outputs.append(policy.query(demo, e["rgb"][3], e["depth"][3].astype(np.float32), e["mask"][3], e["states"][3],
                                    mode=mode)[1])
    assert not np.allclose(outputs[0], outputs[1]), "the rule id has no effect"
