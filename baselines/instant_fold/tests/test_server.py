"""The policy server without model weights: its extras declaration, the camera block it reads, the render_next replies
(a step queries the model exactly when the previous reply asked for renders) and the serving loop."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

SIZE = 16


def write_support(path: Path, n: int = 12) -> None:
    """A rendered support episode (ifold_optic.render layout) with small images."""
    from ifold_optic.common import kept_frames_from_record
    rng = np.random.default_rng(1)
    state = np.zeros((n, 8), np.float32)
    state[:, 0] = np.linspace(0, 0.3, n)
    state[:, 3] = np.pi
    actions = np.zeros((n, 7), np.float32)
    actions[:, 6] = -1
    actions[n // 2:, 6] = 1
    frames, keyframes = kept_frames_from_record(state, actions)
    eef = np.tile(np.eye(4), (n, 1, 1))
    eef[:, :3, 3] = state[:, :3] + [0, 0, 1]
    k = len(frames)
    np.savez_compressed(path, rgb=rng.integers(0, 255, (k, SIZE, SIZE, 3), dtype=np.uint8),
                        depth=rng.uniform(0.5, 1, (k, SIZE, SIZE)).astype(np.float16),
                        mask=rng.random((k, SIZE, SIZE)) > 0.5, frames=np.array(frames), keyframes=np.array(keyframes),
                        eef_T_world=eef, state_replayed=state, state_recorded=state, actions=actions, cam_fovy=45.0,
                        cam_pos=np.array([1.0, 0, 1.5]), cam_mat=camera_matrix())


def camera_matrix() -> np.ndarray:
    forward = np.array([-1.0, 0, -0.8]) / np.linalg.norm([-1.0, 0, -0.8])
    x = np.cross(forward, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(x, forward), -forward], 1)  # MuJoCo camera axes as columns (looks along -z)


def extras_block(rng, cam_mat: np.ndarray) -> dict:
    """A camera block as optic.extras sends it: images mirrored, extrinsics with columns y, z of cam_xmat negated."""
    from optic.extras import encode_array
    from optic.render3d import intrinsics
    seg = rng.integers(-1, 3, (SIZE, SIZE)).astype(np.int16)
    pose = np.eye(4)
    pose[:3, :3] = cam_mat * np.array([1.0, -1.0, -1.0])
    pose[:3, 3] = [1.0, 0, 1.5]
    return {"rgb": encode_array(rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)),
            "depth": encode_array(rng.uniform(0.5, 1, (SIZE, SIZE)).astype(np.float32)),
            "segmentation": encode_array(seg), "fovy": 45.0, "intrinsics": intrinsics(45.0, SIZE).tolist(),
            "extrinsics": pose.tolist()}


class StubPolicy:
    """Stands in for IFoldPolicy: random plans near the current pose, gripper flips now and then."""

    def __init__(self, seed: int = 0, unified: bool = False):
        import torch
        self.torch, self.unified, self.rng, self.queries = torch, unified, np.random.default_rng(seed), 0

    def query(self, demo, rgb, depth, mask, state10, mode=None, frame_valid=True):
        self.queries += 1
        self.last = {"demo": demo, "rgb": rgb, "depth": depth, "mask": mask, "state10": state10,
                     "frame_valid": frame_valid}
        traj = np.zeros((4, 10), np.float32)
        traj[:, :3] = state10[:3] + self.rng.normal(0, 0.02, (4, 3))
        traj[:, 3:9] = [1, 0, 0, 0, 1, 0]
        traj[:, 9] = float(self.rng.random() < 0.5)
        return traj[0], traj


def test_extras_declaration() -> None:
    from optic.extras import validate
    from ifold_optic.policy_server import EXTRAS
    spec = validate(EXTRAS)
    assert spec["cameras"] == {"agentview": ["rgb", "depth", "segmentation"]} and spec["camera_size"] == 256
    assert spec["geom_groups"] == [1, 1, 1, 0, 0, 0] and spec["geoms"] and spec["sites"] == ["gripper0_grip_site"]


def test_camera_block_back_to_camera_orientation() -> None:
    from optic.extras import decode_array
    from ifold_optic.policy_server import camera_frame
    block = extras_block(np.random.default_rng(0), camera_matrix())
    frame = camera_frame(json.loads(json.dumps(block)))
    assert np.array_equal(frame["rgb"], decode_array(block["rgb"])[:, ::-1])
    assert frame["depth"].dtype == np.float32 and frame["segmentation"].dtype == np.int16
    assert np.array_equal(frame["cam_mat"], camera_matrix()) and np.array_equal(frame["cam_pos"], [1.0, 0, 1.5])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_render_next_announces_every_query(tmp_path, seed: int) -> None:
    from ifold_optic.policy_server import SITE, IFoldSession
    write_support(tmp_path / "episode_000007.npz")
    policy = StubPolicy(seed)
    session = IFoldSession(policy, tmp_path, {"policy": "instant_fold"})
    rng = np.random.default_rng(seed)
    geoms = {"geom_role": ["robot", "object", "object"]}
    for case in range(3):
        session.reset(f"/DATA/suite1/data/chunk-000/episode_000007.parquet", 0, 100 + case)
        render, gap, queries = True, 0.08, policy.queries
        for step in range(60):
            observation = {"state": [0.0] * 6 + [gap / 2, -gap / 2],
                           "extras": {"sites": {SITE: {"position": list(rng.normal(0, 0.05, 3) + [0, 0, 1]),
                                                       "rotation": np.eye(3).tolist()}}}}
            if step == 0:
                observation["extras"]["geoms"] = geoms
            if render:
                observation["extras"]["cameras"] = {"agentview": extras_block(rng, camera_matrix())}
            reply = session.predict(json.loads(json.dumps(observation)))
            assert np.asarray(reply["actions"]).shape == (1, 7)
            assert (policy.queries > queries) == render  # a query exactly at the announced steps
            queries, render = policy.queries, reply["render_next"]
            gap = gap if rng.random() < 0.5 else max(0.0, gap + rng.normal(0, 0.01))
        assert policy.queries > 3


def test_empty_context_masks_a_current_frame_demonstration(tmp_path) -> None:
    from ifold_optic.policy_server import SITE, IFoldSession
    policy = StubPolicy()
    session = IFoldSession(policy, None, {}, empty_context=True)   # no renders: the support is never read
    reply = session.reset("/DATA/suite1/data/chunk-000/episode_000007.parquet", 0, 1)
    assert reply["num_demos"] == 0 and "support_keyframes" not in reply
    rng = np.random.default_rng(3)
    observation = {"state": [0.0] * 6 + [0.04, -0.04],
                   "extras": {"sites": {SITE: {"position": [0.1, 0, 1], "rotation": np.eye(3).tolist()}},
                              "geoms": {"geom_role": ["robot", "object", "object"]},
                              "cameras": {"agentview": extras_block(rng, camera_matrix())}}}
    session.predict(json.loads(json.dumps(observation)))
    q = policy.last
    m = q["mask"].astype(np.float32)
    assert q["frame_valid"] is False and q["mask"].any()
    assert q["demo"]["rgb"].shape == (1, SIZE, SIZE, 3) and q["demo"]["states"].shape == (1, 1, 10)
    assert np.array_equal(q["demo"]["rgb"][0], q["rgb"].astype(np.float32) * m[..., None])
    assert np.array_equal(q["demo"]["depth"][0], q["depth"].astype(np.float32) * m)
    assert np.array_equal(q["demo"]["states"][0, 0], q["state10"].astype(np.float32))
    assert q["demo"]["K"].dtype == np.float32


def test_query_without_renders_is_an_error(tmp_path) -> None:
    from ifold_optic.policy_server import SITE, IFoldSession
    write_support(tmp_path / "episode_000007.npz")
    session = IFoldSession(StubPolicy(), tmp_path, {})
    session.reset("/DATA/suite1/data/chunk-000/episode_000007.parquet", 0, 1)
    observation = {"state": [0.0] * 8, "extras": {"sites": {SITE: {"position": [0, 0, 1], "rotation": np.eye(3).tolist()}},
                                                  "geoms": {"geom_role": ["object"]}}}
    with pytest.raises(RuntimeError, match="render"):
        session.predict(observation)


def test_serving_loop(tmp_path, monkeypatch) -> None:
    from ifold_optic import policy_server
    from optic.policy import receive_json, send_json
    import socket
    write_support(tmp_path / "episode_000003.npz")
    (tmp_path / "run").mkdir()
    (tmp_path / "run/ema_epoch667.pt").write_bytes(b"weights")
    monkeypatch.setattr(policy_server, "IFoldPolicy", lambda code, run, checkpoint, device: StubPolicy())
    ready = tmp_path / "ready.json"
    monkeypatch.setattr(sys, "argv", ["server", "--run", str(tmp_path / "run"), "--renders", str(tmp_path),
                                      "--ready", str(ready), "--device", "cpu"])
    server = threading.Thread(target=policy_server.main, daemon=True)
    server.start()
    for _ in range(200):
        if ready.exists():
            break
        time.sleep(0.05)
    content = json.loads(ready.read_text())
    assert content["extras"] == policy_server.EXTRAS
    connection = socket.create_connection(("127.0.0.1", content["port"]), timeout=10)
    send_json(connection, {"operation": "reset", "support_path": "/D/data/chunk-000/episode_000003.parquet",
                           "mode_id": 0, "seed": 5, "stride": 1})
    reply = receive_json(connection)
    assert reply["status"] == "ok" and reply["support_episode"] == 3 and reply["num_demos"] == 1
    observation = {"state": [0.0] * 8, "images_png_base64": {},
                   "extras": {"sites": {policy_server.SITE: {"position": [0, 0, 1], "rotation": np.eye(3).tolist()}},
                              "geoms": {"geom_role": ["robot", "object", "object"]},
                              "cameras": {"agentview": extras_block(np.random.default_rng(0), camera_matrix())}}}
    send_json(connection, {"operation": "predict", "observation": observation})
    reply = receive_json(connection)
    assert reply["status"] == "ok" and len(reply["actions"]) == 1 and isinstance(reply["render_next"], bool)
    send_json(connection, {"operation": "record", "action": reply["actions"][0]})
    assert receive_json(connection)["status"] == "ok"
    connection.close()
    server.join(timeout=10)
    assert not server.is_alive()
