"""ICLR visual-trace labels for OPTIC: the end-effector projected into the policy's third-person camera.

ICLR (Nguyen et al., IROS 2026) labels every step with 5 future gripper pixels: the points at
linspace(t, T-1, 5) of the episode's own end-effector track, divided by the 256-pixel image size
(iclr/data/visual_trace_process_libero.py and dataset_libero_visual_trace.py, repository 1f0f7c7).
OPTIC scenes keep their policy camera fixed, so the track is the recorded eef xyz (state[:, :3]) through
one pinhole camera; nothing is replayed.

Image convention: ICLR's (u, v) is the upright image (row 0 at the top). OPTIC policy pixels are the
robosuite render with both axes reversed (raw[::-1, ::-1]), which is the upright image mirrored left to
right, so the label column is mirrored too (see CONVENTIONS).
"""
from __future__ import annotations

import numpy as np

IMAGE_SIZE = 256
NUM_POINTS = 5
# (flip u, flip v) relative to the upright image; OPTIC stores raw[::-1, ::-1] = upright mirrored left-right.
CONVENTIONS = {"upright": (False, False), "mirror_u": (True, False), "mirror_v": (False, True),
               "rotate_180": (True, True)}
OPTIC_CONVENTION = "mirror_u"


def project(points_world, camera: dict, *, size: int = IMAGE_SIZE, convention: str = OPTIC_CONVENTION) -> np.ndarray:
    """World xyz [..., 3] -> pixel (u, v) [..., 2] of a MuJoCo camera (x right, y up, looking along -z)."""
    position = np.asarray(camera["position"], dtype=np.float64)
    rotation = np.asarray(camera["rotation"], dtype=np.float64).reshape(3, 3)  # columns: camera axes in world
    focal = (size / 2.0) / np.tan(np.radians(float(camera["fovy_deg"])) / 2.0)
    local = (np.asarray(points_world, dtype=np.float64) - position) @ rotation  # = R^T (p - c)
    depth = -local[..., 2]
    if np.any(depth <= 0):
        raise ValueError("A point lies behind the camera")
    u = size / 2.0 + focal * local[..., 0] / depth
    v = size / 2.0 - focal * local[..., 1] / depth
    flip_u, flip_v = CONVENTIONS[convention]
    if flip_u:
        u = size - u
    if flip_v:
        v = size - v
    return np.stack([u, v], axis=-1)


def future_points(track: np.ndarray, n: int = NUM_POINTS) -> np.ndarray:
    """ICLR make_visual_trace: for each step t, the track at n evenly spaced indices from t to the last step."""
    track = np.asarray(track)
    if track.ndim != 2 or not len(track):
        raise ValueError("Expected a nonempty [T, 2] track")
    indices = np.stack([np.linspace(t, len(track) - 1, n, dtype=int) for t in range(len(track))])
    return track[indices]


def episode_labels(state: np.ndarray, camera: dict, *, size: int = IMAGE_SIZE, n: int = NUM_POINTS) -> np.ndarray:
    """[T, 8] OPTIC state -> [T, 2n] float32 labels in units of the image size (ICLR divides pixels by 256)."""
    pixels = project(np.asarray(state)[:, :3], camera, size=size)
    return (future_points(pixels / size, n).reshape(len(pixels), 2 * n)).astype(np.float32)


class TraceLabels:
    """Per-episode ICLR labels of one training view, read from the npz written by iclr_optic.training."""

    def __init__(self, path):
        import json
        from pathlib import Path
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as archive:
            self.meta = json.loads(str(archive["meta"]))
            self.labels = {(self.meta["dataset"], int(key[1:])): archive[key] for key in archive.files if key != "meta"}
        self.width = 2 * int(self.meta["points"])

    def check(self, rows, readers) -> int:
        """Every support and target of the plan has one label row per sampled step; returns the episode count."""
        keys = {(row.support_dataset, row.support_episode) for row in rows} | \
               {(row.target_dataset, row.target_episode) for row in rows}
        for dataset, episode in keys:
            label = self.labels.get((dataset, episode))
            if label is None or label.shape != (readers[dataset].length(episode), self.width):
                raise ValueError(f"Missing or misaligned visual-trace label for {dataset} episode {episode}")
            if not np.isfinite(label).all():
                raise ValueError(f"Nonfinite visual-trace label for {dataset} episode {episode}")
        return len(keys)

    def batch(self, rows, padded_length: int) -> np.ndarray:
        """[B, padded_length, 2n]: support steps then target steps, as join_pair orders them; zero padding."""
        result = np.zeros((len(rows), padded_length, self.width), dtype=np.float32)
        for index, row in enumerate(rows):
            joined = np.concatenate([self.labels[(row.support_dataset, row.support_episode)],
                                     self.labels[(row.target_dataset, row.target_episode)]])
            if len(joined) > padded_length:
                raise ValueError("Visual-trace labels exceed the padding bucket")
            result[index, :len(joined)] = joined
        return result
