"""The policy server: the ready file's extras, reset / predict / record over OPTIC's framing, render_next, and live
clouds from the extras (no model weights)."""
from __future__ import annotations

import json
import socket
import sys
import threading
import time

import numpy as np
import pytest

from test_common import camera_block


class FakeImop:
    """Stands in for imop_optic.policy.Imop: two keyposes, records the clouds it is given."""
    clouds: list = []

    def __init__(self, *, imop, checkpoints, device):
        import torch
        self.torch, self.cursor, self.references, self.last_info = torch, 0, [], {"not_found": False}

    def load_support(self, npz):
        self.cursor, self.references = 0, [0, 1, 2]
        return 3

    @property
    def finished(self):
        return self.cursor >= len(self.references) - 1

    def query(self, cloud, T_now, pose0, open_t):
        FakeImop.clouds.append(cloud)
        self.cursor += 1
        T = T_now.copy()
        T[0, 3] += 0.03
        return T, -1.0


def extras(with_cameras):
    rng = np.random.default_rng(0)
    out = {"sites": {"gripper0_grip_site": {"position": [0.1, 0.0, 1.0], "rotation": np.eye(3).tolist()}},
           "geoms": {"geom_name": ["floor", "cube"], "geom_body": ["world", "cube"], "geom_root_body": ["world", "cube"]}}
    if with_cameras:
        from imop_optic.common import CAMERAS
        depth = rng.uniform(0.5, 1.0, (16, 16)).astype(np.float32)
        rgb = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        geom = np.ones((16, 16), np.int16)
        out["cameras"] = {c: camera_block(rgb, depth + 0.1 * k, geom, np.array([k, 0.0, 2.0]), np.eye(3), 45.0)
                          for k, c in enumerate(CAMERAS)}
    return out


def request(connection, payload):
    from optic.policy import receive_json, send_json
    send_json(connection, payload)
    return receive_json(connection)


def test_server_declares_its_extras_and_promises_renders_only_before_queries(monkeypatch, tmp_path) -> None:
    from imop_optic import policy, policy_server
    from optic.extras import validate
    monkeypatch.setattr(policy, "Imop", FakeImop)
    monkeypatch.setattr(policy_server, "sha256_file", lambda path: "0" * 64)
    clouds = tmp_path / "clouds"
    clouds.mkdir()
    (clouds / "episode_000007.npz").write_bytes(b"")
    ready = tmp_path / "ready.json"
    monkeypatch.setattr(sys, "argv", ["server", "--run", str(tmp_path / "run"), "--model", "match", "--suite", "2",
                                      "--clouds", str(clouds), "--ready", str(ready), "--device", "cpu"])
    server = threading.Thread(target=policy_server.main, daemon=True)
    server.start()
    for _ in range(200):
        if ready.exists():
            break
        time.sleep(0.05)
    content = json.loads(ready.read_text())
    assert validate(content["extras"])["add_cameras"]["ip_left"]["position"] == [0.45, 0.85, 1.65]
    connection = socket.create_connection(("127.0.0.1", content["port"]), timeout=20)
    reply = request(connection, {"operation": "reset", "support_path": "/x/data/chunk-000/episode_000007.parquet",
                                 "mode_id": 0, "seed": 3, "stride": 1})
    assert reply["status"] == "ok" and reply["support_keyframes"] == 3 and reply["support_clouds"] == "episode_000007.npz"
    state = [0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.02, -0.02]
    observation = {"state": state, "images_png_base64": {}, "extras": extras(True)}
    reply = request(connection, {"operation": "predict", "observation": observation})
    assert reply["status"] == "ok" and len(reply["actions"]) == 1 and reply["render_next"] is False
    assert len(FakeImop.clouds) == 1 and FakeImop.clouds[0]["pcd"].shape[1] == 3 and len(FakeImop.clouds[0]["pcd"]) > 8
    renders = []
    for _ in range(40):  # walk the 3 cm line; the arm does not move here, so it tracks to FINAL_MAX_STEPS
        needs = reply["render_next"]
        e = extras(needs)
        e.pop("geoms")
        reply = request(connection, {"operation": "predict", "observation": {"state": state, "images_png_base64": {},
                                                                              "extras": e}})
        assert reply["status"] == "ok"
        renders.append(needs)
        assert request(connection, {"operation": "record", "action": reply["actions"][0]})["status"] == "ok"
    assert sum(renders) == 1 and len(FakeImop.clouds) == 2
    connection.close()
    server.join(timeout=10)
    assert not server.is_alive()


def test_two_demonstrations_are_refused(tmp_path) -> None:
    from imop_optic.policy_server import support_clouds
    with pytest.raises(ValueError):
        support_clouds(tmp_path, ["a.parquet", "b.parquet"])
    with pytest.raises(FileNotFoundError):
        support_clouds(tmp_path, "episode_000001.parquet")
