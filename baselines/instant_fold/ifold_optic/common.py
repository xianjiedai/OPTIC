"""Shared definitions of the Instant-Fold baseline: camera frame, state vector, keyframes, frame downsampling.

Instant-Fold works in the frame of one RGB-D camera (OpenCV convention: x right, y down, z forward). Scene tokens are
DINOv3 features lifted to 3D with the masked depth; hand states are [x, y, z, gripper_closed] in the same frame. Here
the camera is the scene's `agentview` camera, rendered with mujoco.Renderer at 256x256 (the policy input size of
Instant-Fold), and the single Panda arm is one "hand".

State vector (one hand), 10-D: [x, y, z, r1..r6, closed]
  xyz      grip_site position in the agentview OpenCV frame (metres)
  r1..r6   grip_site orientation in that frame, 6-D rotation (first two columns of the rotation matrix, Zhou et al.)
  closed   1 when the last gripper command was "close" (OPTIC action[6] > 0), else 0; frame 0 counts as open
The upstream state is [x, y, z, closed]; the 6-D rotation is added here (Suite 2 pours rotate the end effector by
about 108 degrees and Suite 1 grasps by up to 90 degrees; the upstream model predicts positions only). The gripper
sits last so it lines up with the upstream prediction layout [pose..., gripper_logit].

Keyframes follow upstream sim/utils/data.py:select_keyframes for one gripper: frames where the closed state changes,
plus the last frame, then same-state keyframes at most 3 frames apart are merged. They are the demonstration context.

Downsampling follows upstream downsample_trajectory: keep frame 0, every keyframe, and a frame once the gripper moved
>= 1 cm from the last kept frame. Because OPTIC motions also rotate in place (Suite 2 pouring), a frame is also kept
once the orientation turned by >= ROT_THRESHOLD_RAD; this second rule is an addition.
"""
from __future__ import annotations

import numpy as np

IMAGE_SIZE = 256
CAMERA = "agentview"
NHAND = 1
NHIST = 1
HORIZON = 4              # upstream configs/paper/demo_dense4_stateevt.yaml
EXECUTE_STEPS = 2        # upstream pyflex_client: execute 2 predicted poses, then query again
STATE_DIM = 10
POS_THRESHOLD_M = 0.01   # upstream downsample_trajectory position_threshold
ROT_THRESHOLD_RAD = 0.1  # added (about 5.7 degrees), see module doc
CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera (x right, y up, looks along -z) -> OpenCV camera


def intrinsics(fovy_deg: float, size: int = IMAGE_SIZE) -> np.ndarray:
    """OpenCV K of a square MuJoCo camera render (pixel centres at integer coordinates, as upstream's pixel grid)."""
    f = (size / 2) / np.tan(np.deg2rad(fovy_deg) / 2)
    c = size / 2 - 0.5
    return np.array([[f, 0, c], [0, f, c], [0, 0, 1]], dtype=np.float64)


def cv_from_world(cam_pos: np.ndarray, cam_mat: np.ndarray) -> np.ndarray:
    """4x4 transform world -> OpenCV camera frame, from MuJoCo data.cam_xpos / data.cam_xmat (3x3, columns = axes)."""
    T = np.eye(4)
    T[:3, :3] = CV_FROM_MJ @ np.asarray(cam_mat).reshape(3, 3).T
    T[:3, 3] = -T[:3, :3] @ np.asarray(cam_pos)
    return T


def rot6d_from_matrix(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6): first column then second column."""
    R = np.asarray(R)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def matrix_from_rot6d(r6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) by Gram-Schmidt (Zhou et al. 2019)."""
    r6 = np.asarray(r6, dtype=np.float64)
    a, b = r6[..., :3], r6[..., 3:6]
    x = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-9)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def closed_from_actions(actions: np.ndarray) -> np.ndarray:
    """closed[t] = last gripper command before frame t was "close" (action[6] > 0); frame 0 is open."""
    actions = np.asarray(actions)
    closed = np.zeros(len(actions), dtype=np.float32)
    closed[1:] = (actions[:-1, 6] > 0).astype(np.float32)
    return closed


def state_vectors(eef_T_world: np.ndarray, closed: np.ndarray, T_cv_world: np.ndarray) -> np.ndarray:
    """(T, 4, 4) world end-effector poses + (T,) closed flags -> (T, 10) states in the camera frame."""
    E = np.asarray(eef_T_world, dtype=np.float64)
    pos = E[:, :3, 3] @ T_cv_world[:3, :3].T + T_cv_world[:3, 3]
    rot = np.einsum("ij,tjk->tik", T_cv_world[:3, :3], E[:, :3, :3])
    return np.concatenate([pos, rot6d_from_matrix(rot), np.asarray(closed, np.float64)[:, None]], 1).astype(np.float32)


def select_keyframes(closed: np.ndarray) -> list[int]:
    """Upstream select_keyframes for one gripper (see module doc)."""
    closed = np.asarray(closed) > 0.5
    n = len(closed)
    if n == 0:
        return []
    candidates = {n - 1} | {t for t in range(1, n) if closed[t] != closed[t - 1]}
    selected = sorted(candidates)
    filtered = [selected[0]]
    for t in selected[1:]:
        if closed[t] != closed[filtered[-1]]:
            filtered.append(t)
        elif t - filtered[-1] <= 3:
            filtered[-1] = t
        else:
            filtered.append(t)
    return filtered


def rotation_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def downsample(positions: np.ndarray, rotations: np.ndarray, keyframes: list[int],
               pos_threshold: float = POS_THRESHOLD_M, rot_threshold: float = ROT_THRESHOLD_RAD) -> list[int]:
    """Kept frame indices (sorted): frame 0, keyframes, and frames that moved/turned enough (see module doc)."""
    keep, keyset, last = [0], set(keyframes), 0
    for t in range(1, len(positions)):
        if t in keyset or (np.linalg.norm(positions[t] - positions[last]) >= pos_threshold
                           or rotation_angle(rotations[last], rotations[t]) >= rot_threshold):
            keep.append(t)
            last = t
    return keep


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(aa, dtype=np.float64)).as_matrix()


def kept_frames_from_record(states8: np.ndarray, actions: np.ndarray) -> tuple[list[int], list[int]]:
    """Frames to keep from a recorded episode (8-D state: eef xyz, axis-angle, fingers) and its actions.
    Returns (kept frame indices, keyframes as indices into the full episode). Positions and orientations are compared
    in the world frame, which gives the same distances and angles as the camera frame."""
    closed = closed_from_actions(actions)
    keyframes = select_keyframes(closed)
    keep = downsample(states8[:, :3], axis_angle_to_matrix(states8[:, 3:6]), keyframes)
    return keep, keyframes
