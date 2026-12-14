"""The policy server: OPTIC's protocol client against the serving loop, prompts of one or two supports, the 12-of-16
action plan, the empty context and the mode encoder of a unified checkpoint (no model weights)."""
from __future__ import annotations

from collections import deque
import json
import sys
import threading
import time

import numpy as np
import pytest
import torch


class FakeSession:
    """Stands in for BppSession (which loads a checkpoint): records the requests, plans fixed actions."""
    calls: list = []

    def __init__(self, checkpoint, device, exec_horizon, image_convention, empty_context=False):
        self.identity = {"policy": "bpp", "checkpoint": str(checkpoint), "exec_horizon": exec_horizon}

    def reset(self, support_path, mode_id, seed, stride=1):
        FakeSession.calls.append(("reset", support_path, mode_id, seed, stride))
        return {"support_encoded_frames": 3, "mode_id": mode_id}

    def predict(self, observation):
        FakeSession.calls.append(("predict", len(observation["state"]), sorted(observation["images_png_base64"])))
        return {"actions": [[0.1] * 7, [0.2] * 7]}

    def record(self, action):
        FakeSession.calls.append(("record", action))
        return {}


def test_optic_client_drives_one_connection_then_the_server_exits(monkeypatch, tmp_path) -> None:
    from bpp_optic import policy_server
    from optic.policy import PolicyClient
    monkeypatch.setattr(policy_server, "BppSession", FakeSession)
    (tmp_path / "run/checkpoints").mkdir(parents=True)
    (tmp_path / "run/checkpoints/latest.ckpt").write_bytes(b"")
    ready = tmp_path / "ready.json"
    monkeypatch.setattr(sys, "argv", ["server", "--run", str(tmp_path / "run"), "--ready", str(ready),
                                      "--device", "cpu"])
    server = threading.Thread(target=policy_server.main, daemon=True)
    server.start()
    for _ in range(100):
        if ready.exists():
            break
        time.sleep(0.05)
    client = PolicyClient("127.0.0.1", json.loads(ready.read_text())["port"], timeout_seconds=10)
    assert client.reset(["/a.parquet", "/b.parquet"], 1, 7)["mode_id"] == 1
    observation = {"state": np.zeros(8, np.float32), "image": np.zeros((256, 256, 3), np.uint8),
                   "wrist_image": np.zeros((256, 256, 3), np.uint8)}
    assert client.predict(observation).shape == (2, 7)
    client.record_executed_action(np.full(7, 0.1, np.float32))
    client.close()
    server.join(timeout=10)
    assert not server.is_alive()
    assert FakeSession.calls[0] == ("reset", ["/a.parquet", "/b.parquet"], 1, 7, 1)
    assert FakeSession.calls[1] == ("predict", 8, ["image", "wrist_image"])
    assert FakeSession.calls[2][0] == "record"


class FakePolicy:
    def __init__(self, width: int = 16):
        self.prompts, self.calls = [], 0
        self.obs_encoder = type("Encoder", (), {"prompt_pos_emb": torch.zeros(1, 50, width)})()

    def reset(self, action_exec_horizon):
        self.horizon = action_exec_horizon

    def prompt(self, prompt):
        self.prompts.append(prompt)

    def predict_action(self, obs):
        self.calls += 1
        rng = np.random.default_rng(self.calls)
        return {"action": torch.from_numpy(rng.uniform(-1, 1, (1, 16, 10)).astype(np.float32))}


def session(meta):
    from behavior_prompting.train_network.utils.prompt_util import PromptActionChunker
    from bpp_optic.policy_server import BppSession, used_keys
    s = BppSession.__new__(BppSession)
    s.torch, s.device, s.policy, s.shape_meta = torch, "cpu", FakePolicy(), meta
    s.chunker, s.chunk, s.horizon, s.exec_horizon = PromptActionChunker(meta), 10, 16, 12
    s.image_convention, s.zero_state, s.zero_image, s.empty_context, s.uses_mode = "optic", "none", "none", False, False
    s.rgb_keys = [k for k in used_keys(meta) if meta["obs"][k]["type"] == "rgb"]
    s.lowdim_keys = [k for k in used_keys(meta) if meta["obs"][k]["type"] == "low_dim"]
    s.obs_horizon = {k: int(meta["obs"][k]["horizon"]) for k in used_keys(meta)}
    s.max_support_frames, s.identity, s.ready = int(meta["max_sequence_length"]), {}, False
    return s


@pytest.fixture
def meta():
    from bpp_optic.check import shape_meta
    return shape_meta()


def test_reset_prompts_one_or_two_supports(small_suite, meta) -> None:
    from bpp_optic.convert import train_episodes
    paths = [str(path) for _, path in train_episodes(small_suite["suite"], small_suite["data"])]
    s = session(meta)
    one = s.reset(paths[0], 0, 3)
    assert (one["support_native_frames"], one["support_count"], one["seed"]) == (small_suite["lengths"][0], 1, 3)
    first = s.policy.prompts[-1]
    assert one["support_encoded_frames"] == first["action"].shape[1] == -(-small_suite["lengths"][0] // 10)
    s.reset(paths[1], 0, 3)
    second = s.policy.prompts[-1]
    two = s.reset(paths[:2], 0, 3)
    joined = s.policy.prompts[-1]
    assert two["support_count"] == 2 and two["support_native_frames"] == sum(small_suite["lengths"][:2])
    assert two["support_encoded_frames"] == first["action"].shape[1] + second["action"].shape[1]
    for key, value in joined["obs"].items():
        assert torch.equal(value, torch.cat([first["obs"][key], second["obs"][key]], dim=1)), key
    with pytest.raises(ValueError, match="prompt embedding holds 500"):
        s.reset(paths, 0, 3)  # 540 support frames
    with pytest.raises(ValueError, match="stride"):
        s.reset(paths[0], 0, 3, stride=2)


def test_plan_of_16_actions_executes_12(meta) -> None:
    from bpp_optic.common import action_from_bpp
    from PIL import Image
    import base64
    from io import BytesIO
    s = session(meta)
    s.ready, s.history, s.plan, s.plans = True, deque(maxlen=2), [], 0
    stream = BytesIO()
    Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(stream, format="PNG")
    png = base64.b64encode(stream.getvalue()).decode()
    observation = {"state": [0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.02, 0.02],
                   "images_png_base64": {"image": png, "wrist_image": png}}
    executed = []
    for step in range(25):
        reply = s.predict(observation)
        assert reply["replanned"] == (step % 12 == 0)
        executed.append(reply["actions"][0])
        s.record(reply["actions"][0])
    assert s.plans == 3
    first = action_from_bpp(np.random.default_rng(1).uniform(-1, 1, (16, 10)).astype(np.float32))[:12]
    assert np.allclose(np.asarray(executed[:12]), first)


def test_empty_context_caches_a_zero_length_prompt(meta) -> None:
    s = session(meta)
    s._set_empty_prompt(1)
    encoder = s.policy.obs_encoder
    assert tuple(encoder.prompt_tokens_cache.shape) == (1, 0, 16) and tuple(encoder.prompt_mask_cache.shape) == (1, 0)
    assert encoder.is_prompted


def test_a_unified_checkpoint_is_served_with_this_mode_encoder() -> None:
    from omegaconf import OmegaConf
    from bpp_optic.policy_server import local_mode_encoder
    cfg = OmegaConf.create({"model": {"obs_encoder": {"_target_": "trainer.mode_encoder.ModePairPromptObsEncoder"}}})
    OmegaConf.set_struct(cfg, True)
    local_mode_encoder(cfg)
    assert cfg.model.obs_encoder._target_ == "bpp_optic.mode_encoder.ModePairPromptObsEncoder"
    other = OmegaConf.create({"model": {"obs_encoder": {"_target_": "behavior_prompting.x.PairPromptObsEncoder"}}})
    local_mode_encoder(other)
    assert other.model.obs_encoder._target_ == "behavior_prompting.x.PairPromptObsEncoder"
