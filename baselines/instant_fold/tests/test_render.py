"""The renderer's conversion of optic.render3d output (orientation, task-object mask, depth off the mask) and its
episode selection; no simulator."""
from __future__ import annotations

import json

import numpy as np


def fake_render3d(n_frames: int = 3, size: int = 8) -> dict:
    """render_episode output of the agentview camera (stored mirrored), geoms 0-3: robot, table, object, object."""
    rng = np.random.default_rng(0)
    seg = rng.integers(-1, 4, (n_frames, size, size)).astype(np.int16)
    return {"agentview_rgb": rng.integers(0, 255, (n_frames, size, size, 3), dtype=np.uint8),
            "agentview_depth": rng.uniform(0.5, 2.0, (n_frames, size, size)).astype(np.float32),
            "agentview_segmentation": seg, "frame_index": np.array([0, 2, 5]),
            "geom_role": np.array(["robot", "table", "object", "object"]),
            "state_replayed": np.zeros((6, 8), np.float32)}


def test_images_in_camera_orientation_and_object_mask() -> None:
    from ifold_optic.render import to_instant_fold
    result = fake_render3d()
    recorded = {"state": np.ones((6, 8), np.float32), "actions": np.zeros((6, 7), np.float32)}
    camera = {"cam_fovy": 45.0, "cam_pos": np.zeros(3), "cam_mat": np.eye(3)}
    out = to_instant_fold(result, recorded, [0, 2, 5], [5], np.tile(np.eye(4), (6, 1, 1)), camera)
    assert np.array_equal(out["rgb"], result["agentview_rgb"][:, :, ::-1])  # each frame flipped left-right
    seg = result["agentview_segmentation"][:, :, ::-1]
    assert np.array_equal(out["mask"], (seg == 2) | (seg == 3))
    depth = result["agentview_depth"][:, :, ::-1]
    assert out["depth"].dtype == np.float16
    assert np.array_equal(out["depth"], np.where(out["mask"], depth, 0).astype(np.float16))
    assert list(out["frames"]) == [0, 2, 5] and list(out["keyframes"]) == [5]
    assert sorted(out) == sorted(["rgb", "depth", "mask", "frames", "keyframes", "eef_T_world", "state_replayed",
                                  "state_recorded", "actions", "cam_fovy", "cam_pos", "cam_mat"])


def test_episode_selection(tmp_path) -> None:
    from ifold_optic.render import select
    scenes = [{"episode_index": i, "split": "train" if i < 4 else "test"} for i in range(8)]
    (tmp_path / "suite1").mkdir()
    cases = [{"support_episode": 5, "target_episode": 6}, {"support_episode": 2, "target_episode": 7}]
    (tmp_path / "suite1/cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    assert select("train", scenes, 1, tmp_path) == [0, 1, 2, 3]
    assert select("supports", scenes, 1, tmp_path) == [2, 5]
    assert select("train,supports", scenes, 1, tmp_path) == [0, 1, 2, 3, 5]
    assert select("all", scenes, 1, tmp_path) == list(range(8))
    assert select("3:6,7", scenes, 1, tmp_path) == [3, 4, 5, 7]
