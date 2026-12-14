"""The ICRT inference session with rollout-local cache and strict restore (policy_server.py serves it through
session.OpticIcrtSession). It runs in the training CUDA environment; the simulation side sends two images plus state,
never scoring metadata.
"""
from __future__ import annotations
import base64
from io import BytesIO
from pathlib import Path
import random

import numpy as np

from .common import read_expert, sha256_file, POLICY_CAMERAS


class IcrtSession:
    def __init__(self, config: Path, checkpoint: Path, checkpoint_sha256: str,
                 device: str, inference_precision: str = "bf16") -> None:
        import torch
        import timm
        import yaml
        from icrt.data.vision_preprocess import VisionPreprocessor as ControlledVisionPreprocessor, VisionPreprocessConfig
        from icrt.util.args import ModelConfig, PolicyConfig, SharedConfig, VisionEncoderConfig
        from icrt.util.model_constructor import model_constructor
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Current complete ICRT requires CUDA")
        torch.cuda.set_device(self.device)
        cfg = yaml.safe_load(config.read_text())
        cfg = cfg.get("model_config", cfg)
        if sha256_file(checkpoint) != checkpoint_sha256:
            raise ValueError("Trained checkpoint differs from supplied trusted SHA256")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("schema") != "icrt_v2_complete_checkpoint_v1":
            raise ValueError("Expected the complete trained checkpoint format")
        self.binding = payload["binding"]
        self.checkpoint_sha256 = checkpoint_sha256
        self.completed_passes = int(payload["progress"]["pass_index"])
        if cfg != self.binding["model_config"]:
            raise ValueError("Inference configuration differs from checkpoint model binding")
        # Training exports the same model-only dictionaries; paths are deployment bindings.
        policy = PolicyConfig(**cfg["model_cfg"]["policy_cfg"])
        vision = VisionEncoderConfig(**cfg["model_cfg"]["vision_encoder_cfg"])
        shared = SharedConfig(**cfg["shared_cfg"])
        self.model = model_constructor(model_config=ModelConfig(policy_cfg=policy, vision_encoder_cfg=vision),
                                       shared_config=shared, train=False).to(self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        self.preprocessor = ControlledVisionPreprocessor(VisionPreprocessConfig.from_timm_data_config(
            timm.data.resolve_data_config(self.model.vision_encoder.model.pretrained_cfg))).to(self.device)
        self.precision = inference_precision
        self.last_observation = self.last_action = None
        self.start_pos, self.mode_id = 0, None
        self.trained_context_frames = int(shared.seq_length)

    def _autocast(self):
        import contextlib
        return (self.torch.amp.autocast("cuda", dtype=self.torch.bfloat16)
                if self.precision == "bf16" else contextlib.nullcontext())

    def reset(self, support_path: str, mode_id: int, seed: int, stride: int) -> dict:
        if mode_id not in (0, 1) or stride not in (1, 2):
            raise ValueError("Expected explicit mode_id 0/1 and authorized stride 1/2")
        if stride != self.binding["stride"]:
            raise ValueError("Inference cadence differs from trained checkpoint")
        if self.binding["condition"] == "match" and mode_id != 0:
            raise ValueError("Match-only checkpoint requires frozen mode_id=0")
        if self.completed_passes != 20 or int(self.binding["passes"]) != 20:
            raise ValueError("The evaluation accepts only completed pass-20 checkpoints")
        self.mode_id = mode_id
        random.seed(seed); np.random.seed(seed % (2**32)); self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        self.model.reset(action_exec_horizon=1)
        # reset() clears action queues in the upstream model; clear actual KV
        # storage too, so every rollout begins with a literal independent cache.
        with self.torch.inference_mode():
            for module in self.model.modules():
                for name in ("cache_k", "cache_v"):
                    cache = getattr(module, name, None)
                    if cache is not None:
                        cache.zero_()
        self.start_pos = 0
        self.last_observation = self.last_action = None
        episode = read_expert(support_path, POLICY_CAMERAS)
        rgb = np.stack([episode.images[camera][::stride] for camera in POLICY_CAMERAS], axis=1)
        proprio = episode.state[::stride]
        controls = episode.actions[::stride]
        eos = np.zeros((len(controls), 1), dtype=np.float32); eos[-1] = 1
        actions = np.concatenate([controls, eos], axis=-1)
        with self.torch.inference_mode(), self._autocast():
            for first in range(0, len(controls), 16):
                last = min(first + 16, len(controls))
                data = {"observation": self.preprocessor(self.torch.from_numpy(rgb[None, first:last]).to(self.device)),
                        "proprio": self.torch.from_numpy(proprio[None, first:last]).to(self.device),
                        "action": self.torch.from_numpy(actions[None, first:last]).to(self.device)}
                # No mode embedding on support, matching the target-only training contract.
                self.model.forward_inference(data, self.start_pos)
                self.start_pos += 2 * (last - first)
        return {"support_native_frames": len(episode.actions), "support_encoded_frames": len(controls),
                "stride": stride, "mode_id": mode_id, "trained_context_frames": self.trained_context_frames,
                "training_condition": self.binding["condition"], "suite": self.binding["suite_id"],
                "completed_passes": self.completed_passes, "inference_precision": self.precision, "batch_size": 1,
                "checkpoint_sha256": self.checkpoint_sha256}

    def predict(self, observation: dict) -> dict:
        from PIL import Image
        if self.mode_id is None:
            raise RuntimeError("Policy reset was not called")
        if self.last_observation is not None and self.last_action is None:
            raise RuntimeError("Executed action was not recorded after the previous query")
        if set(observation) != {"state", "images_png_base64"}:
            raise ValueError("Policy observation contains non-allowlisted fields")
        pixels = []
        for camera in POLICY_CAMERAS:
            with Image.open(BytesIO(base64.b64decode(observation["images_png_base64"][camera]))) as image:
                pixels.append(np.asarray(image.convert("RGB")).copy())
        rgb = np.stack(pixels)[None, None]
        state = np.asarray(observation["state"], dtype=np.float32)[None, None]
        if rgb.shape != (1, 1, 2, 256, 256, 3) or state.shape != (1, 1, 8):
            raise ValueError("Unexpected policy input shapes")
        current = {"observation": self.preprocessor(self.torch.from_numpy(rgb).to(self.device)),
                   "proprio": self.torch.from_numpy(state).to(self.device)}
        query = dict(current)
        if self.last_observation is not None:
            query = {key: self.torch.cat([self.last_observation[key], value], dim=1) for key, value in current.items()}
        query["action"] = self.last_action
        query["mode_id"] = self.torch.tensor([self.mode_id], dtype=self.torch.long, device=self.device)
        with self.torch.inference_mode(), self._autocast():
            actions, _ = self.model.forward_inference(query, self.start_pos)
        if not self.torch.isfinite(actions).all():
            raise FloatingPointError("Nonfinite policy action")
        if self.last_observation is not None:
            self.start_pos += 2
        self.last_observation = current
        self.last_action = None
        context_frames = self.start_pos // 2 + 1
        return {"actions": actions[0].float().cpu().tolist(), "online_context_frames": context_frames,
                "beyond_trained_context": context_frames > self.trained_context_frames}

    def record(self, action: list[float]) -> dict:
        value = np.asarray(action, dtype=np.float32)
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError("Executed action must be finite action[7]")
        self.last_action = self.torch.from_numpy(value[None, None]).to(self.device)
        return {}

