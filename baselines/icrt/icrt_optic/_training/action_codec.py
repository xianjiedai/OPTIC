"""Action codecs of the ICRT baseline: frozen absolute-position (default) or native delta, chosen per run.

absolute  the model reads and predicts the absolute end-effector goal xyz (current xyz + 0.05 m x native delta,
          centred and in 0.1 m units); rotation and gripper stay native.
delta     the model reads and predicts the controller's native action unchanged: delta xyz (one unit = 0.05 m per
          step), delta rotation and gripper. Proprio stays absolute, as in ICRT (Fu et al. 2024, Sec. IV-A).
A process uses one codec: training selects it from --action-codec, the policy server from the checkpoint binding.
Both codecs are per control step, so the contract also records the control rate ("native_fps", 10 for OPTIC data).
"""
from __future__ import annotations

import copy
import numpy as np

CONTRACT = {
    "schema": "centered_absolute_eef_xyz_native_rotation_grip_v1",
    "center_world_m": [-0.1654518919531256, -0.0016222227714024484, 1.065184735110961],
    "unit_m": 0.1,
    "native_translation_scale_m": 0.05,
    "native_fps": 20,
    "stride": 1,
    "supervised_and_executed_offsets": [0],
    "rotation_gripper": "unchanged_native",
    "history": "encode_actual_bounded_action_with_its_pre_action_state",
    "loss": "XYZ_prediction_and_label_scaled_by2_before_native_loss; other_dimensions_unchanged",
}


DELTA_CONTRACT = {
    "schema": "native_delta_eef_xyz_native_rotation_grip_v1",
    "native_translation_scale_m": 0.05,
    "native_fps": 20,
    "stride": 1,
    "supervised_and_executed_offsets": [0],
    "translation": "unchanged_native_delta",
    "rotation_gripper": "unchanged_native",
    "proprio": "unchanged_absolute",
    "history": "the_actual_bounded_native_action",
    "loss": "native_dimensions_unchanged",
}
CODECS = {"absolute": CONTRACT, "delta": DELTA_CONTRACT}
RATES = (20, 10)
_active, _active_fps = "absolute", 20


def _with_rate(base, fps):
    return {**copy.deepcopy(base), "native_fps": fps}


def select_codec(name, fps=20):
    global _active, _active_fps
    if name not in CODECS or fps not in RATES:
        raise ValueError(f"Unknown action codec {name!r} or rate {fps}")
    _active, _active_fps = name, fps


def codec_of(binding):
    """(codec name, control rate) of a checkpoint binding."""
    for name, value in CODECS.items():
        for fps in RATES:
            if binding.get("action_representation") == _with_rate(value, fps):
                return name, fps
    raise ValueError("Checkpoint action representation matches no known codec")


def known_contracts():
    return [_with_rate(value, fps) for value in CODECS.values() for fps in RATES]


def contract():
    return _with_rate(CODECS[_active], _active_fps)


def validate_binding(binding):
    name, _ = codec_of(binding)
    if binding.get("stride") != 1 or binding.get("action_objective") not in ("executed_first", "all_future"):
        raise ValueError("Require native-rate first-action execution")
    if name == "absolute" and binding.get("action_objective") != "executed_first":
        raise ValueError("The absolute codec is trained on the executed first action only")


def blank_support_coordinates(proprio, action):
    """Zero a support demonstration's proprio and encoded control coordinates, keeping only its EOS flag.

    Works on [T, 8] inference streams and [T, horizon, 8] training labels alike: the last axis is state8
    for proprio and control7 + eos for action.
    """
    proprio, action = np.asarray(proprio), np.asarray(action)
    if proprio.shape[-1:] != (8,) or action.shape[-1:] != (8,) or proprio.shape[:-1] != action.shape[:-1]:
        raise ValueError("Blanking expects aligned state8 and control7+eos support streams")
    blank_action = np.zeros_like(action)
    blank_action[..., 7] = action[..., 7]
    return np.zeros_like(proprio), blank_action


def _arrays(state, action):
    state, action = np.asarray(state), np.asarray(action)
    if state.shape[:-1] != action.shape[:-1] or state.shape[-1:] != (8,) or action.shape[-1:] != (7,):
        raise ValueError("Aligned pre-action state8/action7 required")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Nonfinite state/action")
    return state, action


def encode(state, native_action):
    state, native_action = _arrays(state, native_action)
    if np.any(np.abs(native_action[..., :3]) > 1):
        raise ValueError("Encode actual bounded native translation only")
    result = native_action.astype(np.float32, copy=True)
    if _active == "delta":
        return result
    goal = state[..., :3].astype(np.float64) + 0.05 * native_action[..., :3].astype(np.float64)
    result[..., :3] = (goal - np.asarray(CONTRACT["center_world_m"])) / 0.1
    return result


def decode(state, predicted_action):
    """Decode only head0 against current state; caller applies native safety limits."""
    state, predicted_action = _arrays(state, predicted_action)
    result = predicted_action.astype(np.float32, copy=True)
    if _active == "absolute":
        goal = np.asarray(CONTRACT["center_world_m"]) + 0.1 * predicted_action[..., :3].astype(np.float64)
        result[..., :3] = (goal - state[..., :3].astype(np.float64)) / 0.05
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite decoded action")
    return result


def native_unit_loss(loss_function, prediction, target, action_dim=7):
    """Preserve physical translation loss scale for either L1 or squared losses."""
    if action_dim != 7 or prediction.shape != target.shape or prediction.shape[-1] % 7:
        raise ValueError("Expected flat native ICRT action7 chunks")
    xyz = 2. if _active == "absolute" else 1.  # absolute units are 0.1 m, native delta units 0.05 m
    scale = prediction.new_tensor([xyz, xyz, xyz, 1., 1., 1., 1.]).repeat(prediction.shape[-1] // 7)
    return loss_function(prediction * scale, target * scale)
