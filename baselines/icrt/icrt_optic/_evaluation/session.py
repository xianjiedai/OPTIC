"""ICRT inference session of the OPTIC evaluation, with explicit local paths.

Model construction reads the transformer configuration from this checkout and the CrossMAE weight from an explicit,
hash-checked path instead of the absolute paths recorded in the checkpoint binding. For the same reason the supplied
binding.json must equal the checkpoint's binding in every field but those paths, which are compared by file name only
(common.binding_differences), so a moved run or a rewritten path prefix still loads. A checkpoint trained with an input
ablation sees the same zeroed streams here (support at reset, target at every step); --test-support-intervention
empty evaluates the same checkpoint with no support in the context."""
from __future__ import annotations

import json
from types import MethodType
from pathlib import Path
import base64
from io import BytesIO
import random
import numpy as np
from .common import binding_differences, read_binding, read_expert, POLICY_CAMERAS
from .._training.action_codec import (blank_support_coordinates, codec_of, contract, decode, encode, select_codec,
                                   validate_binding)

from .._training.pair_data import INPUT_ABLATIONS
from .icrt_policy_server import IcrtSession


ROOT = Path(__file__).resolve().parents[2]  # baselines/icrt
REPOSITORY = ROOT.parents[1]  # OPTIC
# What the context holds at test time, for one and the same checkpoint (training and the binding check are untouched):
# "none" is the support demonstration(s) of the case; "empty" leaves the support out entirely, so the context holds
# only the target rollout (length 0, start_pos 0, no support token).
TEST_SUPPORT_INTERVENTIONS = ("none", "empty")
TRANSFORMER_CONFIG = "baselines/icrt/config/model_config/custom_transformer.json"


def _verified(path: Path, digest: str, what: str) -> str:
    from .common import sha256_file
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f"{what} is missing or differs from its pinned SHA256: {path}")
    return str(path)


class OpticIcrtSession(IcrtSession):
    def __init__(self, *args, **kwargs):
        # Builds the model from this checkout's configuration.
        import torch
        import timm
        from .common import sha256_file
        from icrt.data.vision_preprocess import VisionPreprocessor as ControlledVisionPreprocessor, VisionPreprocessConfig
        from icrt.util.args import ModelConfig, PolicyConfig, SharedConfig, VisionEncoderConfig
        from icrt.util.model_constructor import model_constructor
        from .._training.run_state import validate_checkpoint_payload

        names = ("config", "checkpoint", "checkpoint_sha256", "device", "inference_precision", "crossmae")
        values = {"inference_precision": "bf16", **dict(zip(names, args)), **kwargs}
        config, checkpoint = Path(values["config"]), Path(values["checkpoint"])
        self.test_support_intervention = values.get("test_support_intervention", "none")
        if self.test_support_intervention not in TEST_SUPPORT_INTERVENTIONS:
            raise ValueError(f"Unknown test support intervention {self.test_support_intervention}")
        self.torch, self.device = torch, torch.device(values["device"])
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Current complete ICRT requires CUDA")
        torch.cuda.set_device(self.device)
        supplied = read_binding(config)
        cfg = supplied.get("model_config", supplied)
        if sha256_file(checkpoint) != values["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA256 mismatch")
        payload = validate_checkpoint_payload(torch.load(checkpoint, map_location="cpu", weights_only=False))
        self.binding, self.checkpoint_sha256 = payload["binding"], values["checkpoint_sha256"]
        validate_binding(self.binding)
        select_codec(*codec_of(self.binding))  # serve with the codec and rate the checkpoint was trained with
        self.completed_passes = int(payload["progress"]["pass_index"])
        differences = binding_differences(supplied, self.binding)
        if differences:  # absolute paths count by file name only, so a moved run or a path rewrite still loads
            raise ValueError(f"{config} differs from the checkpoint binding at {', '.join(differences[:8])}"
                             + (f" and {len(differences) - 8} more" if len(differences) > 8 else ""))
        policy_cfg = dict(cfg["model_cfg"]["policy_cfg"])
        lock = json.loads((ROOT / "icrt_optic/_training/source_file_lock.json").read_text())["files"]
        policy_cfg["scratch_llama_config"] = _verified(REPOSITORY / TRANSFORMER_CONFIG, lock[TRANSFORMER_CONFIG],
                                                       "Transformer configuration")
        vision_cfg = dict(cfg["model_cfg"]["vision_encoder_cfg"])
        vision_cfg["vision_encoder"] = _verified(Path(values["crossmae"]), self.binding["crossmae_sha256"],
                                                 "CrossMAE construction weight")
        self.model = model_constructor(model_config=ModelConfig(
            policy_cfg=PolicyConfig(**policy_cfg),
            vision_encoder_cfg=VisionEncoderConfig(**vision_cfg)),
            shared_config=SharedConfig(**cfg["shared_cfg"]), train=False).to(self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        self.preprocessor = ControlledVisionPreprocessor(VisionPreprocessConfig.from_timm_data_config(
            timm.data.resolve_data_config(self.model.vision_encoder.model.pretrained_cfg))).to(self.device)
        self.precision = values["inference_precision"]
        self.last_observation = self.last_action = None
        self.start_pos, self.mode_id = 0, None
        self.trained_context_frames = int(cfg["shared_cfg"]["seq_length"])
        del payload
        if self.precision != "fp32":
            return
        # The pinned upstream constructor makes the transformer in float16
        # when train=False. Convert before restoring, so loading does not round
        # the checkpoint's float32 weights through float16 first.
        checkpoint = kwargs.get("checkpoint", args[1] if len(args) > 1 else None)
        payload = self.torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.float()
        self.model.load_state_dict(payload["model"], strict=True)
        if any(parameter.dtype != self.torch.float32 for parameter in self.model.parameters()):
            raise RuntimeError("Full-float32 inference requires float32 model parameters")
        for name, parameter in self.model.named_parameters():
            if not self.torch.equal(parameter.detach().cpu(), payload["model"][name].float()):
                raise RuntimeError(f"Checkpoint restoration changed parameter {name}")
        del payload
        # Upstream ICRT.forward_inference has its own unconditional BF16
        # autocast. Disable it inside the transformer call as well as in the
        # outer IcrtSession, without editing shared ICRT source or other jobs.
        original = self.model.llama.forward_inference
        torch = self.torch

        def full_precision_transformer(_module, hidden, *call_args, **call_kwargs):
            with torch.amp.autocast("cuda", enabled=False):
                result = original(hidden.float(), *call_args, **call_kwargs)
            if result.dtype != torch.float32:
                raise RuntimeError("Transformer diagnostic silently reduced precision")
            return result

        self.model.llama.forward_inference = MethodType(full_precision_transformer, self.model.llama)

    def reset(self, support_path: str | list[str], mode_id: int, seed: int, stride: int) -> dict:
        """support_path is one expert parquet, or a list of two prompted in order (two-demonstration cases)."""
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
        self._codec_pre_action_state = None
        if self.test_support_intervention == "empty":  # start_pos stays 0: the context holds only the target
            return self._reset_receipt(0, 0, 0, stride, mode_id, False)
        paths = [support_path] if isinstance(support_path, str) else list(support_path)
        if not 1 <= len(paths) <= 2 or not all(isinstance(path, str) for path in paths):
            raise ValueError("Expected one support path or a list of two")
        vision_only = bool(self.binding.get("vision_only_support", False))
        blank = self._input_ablation()
        native_frames = encoded_frames = 0
        for path in paths:
            episode = read_expert(path, POLICY_CAMERAS)
            rgb = np.stack([episode.images[camera][::stride] for camera in POLICY_CAMERAS], axis=1)
            proprio = episode.state[::stride]
            controls = encode(proprio, episode.actions[::stride])
            # Every support ends with its own EOS, as training joins them.
            eos = np.zeros((len(controls), 1), dtype=np.float32); eos[-1] = 1
            actions = np.concatenate([controls, eos], axis=-1)
            if vision_only:  # images-only support, exactly as trained: no proprio or control coordinates to copy
                proprio, actions = blank_support_coordinates(proprio, actions)
            if "support_state" in blank:  # an input-ablation checkpoint sees the support as it was trained
                proprio = np.zeros_like(proprio)
            if "support_image" in blank:
                rgb = np.zeros_like(rgb)
            with self.torch.inference_mode(), self._autocast():
                for first in range(0, len(controls), 16):
                    last = min(first + 16, len(controls))
                    data = {"observation": self.preprocessor(self.torch.from_numpy(rgb[None, first:last]).to(self.device)),
                            "proprio": self.torch.from_numpy(proprio[None, first:last]).to(self.device),
                            "action": self.torch.from_numpy(actions[None, first:last]).to(self.device)}
                    # No mode embedding on support, matching the target-only training contract.
                    self.model.forward_inference(data, self.start_pos)
                    self.start_pos += 2 * (last - first)
            native_frames += len(episode.actions)
            encoded_frames += len(controls)
        return self._reset_receipt(native_frames, encoded_frames, len(paths), stride, mode_id, vision_only)

    def _reset_receipt(self, native_frames, encoded_frames, support_count, stride, mode_id, vision_only):
        return {"support_native_frames": native_frames, "support_encoded_frames": encoded_frames,
                **({"support_count": support_count} if support_count > 1 else {}),
                "stride": stride, "mode_id": mode_id, "vision_only_support": vision_only,
                "input_ablation": self.binding.get("input_ablation", "none"),
                "test_support_intervention": self.test_support_intervention, "context_start_pos": self.start_pos,
                "trained_context_frames": self.trained_context_frames,
                "training_condition": self.binding["condition"], "suite": self.binding["suite_id"],
                "completed_passes": self.completed_passes, "inference_precision": self.precision, "batch_size": 1,
                "checkpoint_sha256": self.checkpoint_sha256,
                "action_representation": contract(), "full_fp32_verified": self.precision == "fp32"}

    def _input_ablation(self):
        return INPUT_ABLATIONS[self.binding.get("input_ablation", "none")]

    def _blank_target(self, observation):
        """Zero the target inputs the checkpoint was trained without; the codec still uses the true state."""
        blank = self._input_ablation()
        if not blank:
            return observation
        from PIL import Image
        observation = dict(observation)
        if "target_state" in blank:
            observation["state"] = [0.0] * len(observation["state"])
        if "target_image" in blank:
            images = {}
            for camera, encoded in observation["images_png_base64"].items():
                with Image.open(BytesIO(base64.b64decode(encoded))) as image:
                    size = image.size
                black = BytesIO()
                Image.new("RGB", size).save(black, format="PNG")
                images[camera] = base64.b64encode(black.getvalue()).decode()
            observation["images_png_base64"] = images
        return observation

    def predict(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        response = super().predict(self._blank_target(observation))
        encoded = np.asarray(response["actions"], dtype=np.float32)
        if encoded.shape != (16, 7):
            raise ValueError("Expected16 ICRT prediction heads")
        # Preserve the wire shape; untrained future heads are explicit zero placeholders.
        native = np.zeros_like(encoded)
        native[0] = decode(state, encoded[0])
        self._codec_pre_action_state = state.copy()
        response["actions"] = native.tolist()
        response["action_representation"] = contract()
        response["executable_offsets"] = [0]
        return response

    def record(self, action):
        if self._codec_pre_action_state is None or self.last_action is not None:
            raise RuntimeError("Each prediction needs exactly one executed native action")
        encoded = encode(self._codec_pre_action_state, np.asarray(action, dtype=np.float32))
        return super().record(encoded.tolist())
