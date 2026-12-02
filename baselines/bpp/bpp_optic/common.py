"""One preprocessing path shared by the zarr converter and the policy server, so training and serving see the same
inputs. OPTIC data and the evaluation runners deliver policy-ready 256x256 RGB (already rotated 180 degrees), an
8-D state (eef xyz, eef axis-angle, two finger joints) and a 7-D OSC delta action in [-1, 1]. BPP's LIBERO inputs
have exactly these meanings, so the mapping is:
  agentview_rgb   <- image        (bilinear 256 -> 224, rounded back to uint8; never flipped here)
  eye_in_hand_rgb <- wrist_image
  ee_pos          <- state[0:3]
  ee_ori          <- rot6d(state[3:6])
  gripper_states  <- state[6:8]
  action (10-D)   <- [a[0:3], rot6d(a[3:6]), a[6]]   (BPP's LIBERO action, undone after prediction)
"""
from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np

IMAGE_SIZE = 224
NATIVE_IMAGE_SIZE = 256
CAMERAS = (("agentview_rgb", "image"), ("eye_in_hand_rgb", "wrist_image"))  # BPP key, OPTIC key
LOWDIM_KEYS = ("ee_pos", "ee_ori", "gripper_states")
STATE_DIM, ACTION_DIM, BPP_ACTION_DIM = 8, 7, 10
# Input ablations (task.dataset.zero_state / zero_image): "all" removes the stream from the support prompt and from the
# current observation, in training and in the policy server, which reads the setting from the checkpoint.
ABLATION_MODES = ("none", "all")


def ablates(mode: str) -> bool:
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unknown input ablation {mode}; expected one of {ABLATION_MODES}")
    return mode == "all"


def zero_lowdim(obs: dict) -> None:
    """Zero the raw low-dimensional inputs in place, before the model's normalizer. The normalizer stays fitted on the
    real data, so the zeros map to one constant and the stream carries no information. Images and actions stay."""
    for key in LOWDIM_KEYS:
        if key in obs:
            obs[key] = np.zeros_like(obs[key])


def zero_rgb(obs: dict) -> None:
    """Black frames in place: the float CHW policy images (the image normalizer is the identity)."""
    for key, _ in CAMERAS:
        if key in obs:
            obs[key] = np.zeros_like(obs[key])


_rotation = None


def rotation():
    global _rotation
    if _rotation is None:
        from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
        _rotation = RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d")
    return _rotation


def decode_image(value: Any) -> np.ndarray:
    """A LeRobot image cell (struct with bytes) or PNG/JPEG bytes -> HxWx3 uint8, pixels untouched."""
    from PIL import Image
    if isinstance(value, dict):
        value = value["bytes"]
    with Image.open(BytesIO(value)) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def resize_uint8(images: np.ndarray) -> np.ndarray:
    """(T, 256, 256, 3) uint8 -> (T, 224, 224, 3) uint8 with BPP's own resize (bilinear, align_corners=False)."""
    import torch
    import torch.nn.functional as F
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError(f"Expected (T, H, W, 3) uint8 images, got {images.shape}/{images.dtype}")
    if images.shape[1:3] == (IMAGE_SIZE, IMAGE_SIZE):
        return images.copy()
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = (x * 255.0).round().clamp(0, 255).to(torch.uint8)
    return x.permute(0, 2, 3, 1).contiguous().numpy()


def lowdim_from_state(state: np.ndarray) -> dict[str, np.ndarray]:
    state = np.asarray(state, dtype=np.float32)
    if state.shape[-1] != STATE_DIM or not np.isfinite(state).all():
        raise ValueError(f"Expected finite state[..., {STATE_DIM}], got {state.shape}")
    return {"ee_pos": state[..., 0:3].copy(),
            "ee_ori": rotation().forward(state[..., 3:6]).astype(np.float32),
            "gripper_states": state[..., 6:8].copy()}


def action_to_bpp(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1] != ACTION_DIM or not np.isfinite(action).all():
        raise ValueError(f"Expected finite action[..., {ACTION_DIM}], got {action.shape}")
    rot6d = rotation().forward(action[..., 3:6]).astype(np.float32)
    return np.concatenate([action[..., 0:3], rot6d, action[..., 6:7]], axis=-1).astype(np.float32)


def action_from_bpp(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32)
    if action.shape[-1] != BPP_ACTION_DIM:
        raise ValueError(f"Expected action[..., {BPP_ACTION_DIM}], got {action.shape}")
    axis_angle = rotation().inverse(action[..., 3:9]).astype(np.float32)
    return np.concatenate([action[..., 0:3], axis_angle, action[..., 9:10]], axis=-1).astype(np.float32)


def read_episode(path, *, columns=("image", "wrist_image", "state", "actions")) -> dict[str, np.ndarray]:
    """One LeRobot parquet episode -> BPP arrays (images resized to 224, lowdim and 10-D actions)."""
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=list(columns) + ["frame_index"])
    frames = np.asarray(table.column("frame_index").to_pylist())
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError(f"Noncontiguous frame_index in {path}")
    result = {}
    if "state" in columns:
        result.update(lowdim_from_state(np.asarray(table.column("state").to_pylist(), dtype=np.float32)))
    if "actions" in columns:
        result["action"] = action_to_bpp(np.asarray(table.column("actions").to_pylist(), dtype=np.float32))
    for bpp_key, optic_key in CAMERAS:
        if optic_key in columns:
            images = np.stack([decode_image(cell) for cell in table.column(optic_key).to_pylist()])
            if images.shape[1:] != (NATIVE_IMAGE_SIZE, NATIVE_IMAGE_SIZE, 3):
                raise ValueError(f"{path}: {optic_key} is {images.shape[1:]}, expected 256x256x3")
            result[bpp_key] = resize_uint8(images)
    return result


def images_to_float_chw(images: np.ndarray) -> np.ndarray:
    """(T, 224, 224, 3) uint8 -> (T, 3, 224, 224) float32 in [0, 1], the tensor BPP's encoders take."""
    if images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Expected 224x224 images, got {images.shape}")
    return np.ascontiguousarray(np.moveaxis(images, -1, 1)).astype(np.float32) / 255.0
