"""Labels, live clouds from the observation extras, invariant-region labels."""
from __future__ import annotations

import numpy as np
import pytest

from imop_optic import common


def table(rows):
    return {"geom_name": [r[0] for r in rows], "geom_body": [r[1] for r in rows], "geom_root_body": [r[2] for r in rows]}


def test_instance_labels_follow_the_top_level_bodies() -> None:
    rows = [("floor", "world", "world"), ("robot0_link1", "robot0_link1", "robot0_base"),
            ("gripper0_finger", "gripper0_finger", "robot0_base"), ("table_top", "table", "table"),
            ("cup_a", "cup_a_main", "cup_a"), ("cup_a_handle", "cup_a_handle", "cup_a"), ("box", "box", "box")]
    labels, names = common.instance_labels(table(rows), 1)
    assert labels.tolist() == [0, 0, 0, 0, 1, 1, 2] and names == ["cup_a", "box"]


def test_suite2_candies_are_one_instance_and_suite3_sockets_one_each() -> None:
    rows = [("candy_ball_0", "candy_ball_0", "candy_ball_0"), ("candy_ball_1", "candy_ball_1", "candy_ball_1"),
            ("candy_cup_1", "candy_cup_1", "candy_cup_1")]
    labels, names = common.instance_labels(table(rows), 2)
    assert labels.tolist() == [1, 1, 2] and names == ["candies", "candy_cup_1"]
    rows = [("panel_port_0_sleeve", "panel", "panel"), ("panel_port_1_hole", "panel", "panel"),
            ("panel_plate", "panel", "panel")]
    labels, names = common.instance_labels(table(rows), 3)
    assert labels.tolist() == [1, 2, 3] and names == ["panel_port_0", "panel_port_1", "panel"]


def camera_block(rgb, depth, geom, cam_pos, cam_mat, fovy):
    """An extras camera block as optic.extras sends it: images mirrored, extrinsics in OpenCV axes."""
    from optic.extras import encode_array
    pose = np.eye(4)
    pose[:3, :3] = cam_mat * np.array([1.0, -1.0, -1.0])
    pose[:3, 3] = cam_pos
    return {"rgb": encode_array(rgb[:, ::-1]), "depth": encode_array(depth[:, ::-1]),
            "segmentation": encode_array(geom[:, ::-1]), "fovy": fovy, "extrinsics": pose.tolist()}


def test_camera_points_undo_the_mirror_and_the_axes_exactly() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    depth = rng.uniform(0.5, 1.5, (16, 16)).astype(np.float32)
    geom = rng.integers(-1, 4, (16, 16)).astype(np.int16)
    from scipy.spatial.transform import Rotation
    cam_mat, cam_pos = Rotation.from_rotvec([0.3, -0.2, 1.0]).as_matrix(), np.array([0.4, -0.1, 1.2])
    foreground = np.array([False, True, False, True])
    xyz, colours = common.camera_points(camera_block(rgb, depth, geom, cam_pos, cam_mat, 45.0), foreground)
    valid = (geom >= 0) & foreground[np.clip(geom, 0, None)]
    ref, (r, c) = common.backproject(depth, valid, 45.0, cam_pos, cam_mat)
    assert xyz.tobytes() == ref.tobytes() and colours.tobytes() == rgb[r, c].tobytes()


def test_extras_declaration_is_valid_for_every_suite() -> None:
    from optic.extras import validate
    for suite in (1, 2, 3):
        spec = validate(common.extras_declaration(suite))
        assert sorted(spec["cameras"]) == sorted(common.CAMERAS)
        assert spec["geom_groups"] == [1, 1, 1, 0, 0, 0] and spec["geoms"] and spec["sites"] == [common.GRIP_SITE]
        assert set(spec["add_cameras"]) == {"ip_left", "ip_right"}


def test_key_instances_grasped_then_receiver() -> None:
    # instance 1 at the origin (grasped), 2 near where it is carried (receiver), 3 far away
    def cloud(held_at):
        pts = np.concatenate([np.zeros((5, 3)) + held_at, np.full((5, 3), [0.5, 0.0, 0.0]),
                              np.full((5, 3), [2.0, 2.0, 0.0])])
        return pts, np.repeat([1, 2, 3], 5)
    frames = [cloud(np.zeros(3)), cloud(np.zeros(3)), cloud(np.array([0.48, 0, 0])), cloud(np.array([0.48, 0, 0]))]
    eef = np.stack([np.eye(4)] * 4)
    open_ = np.array([common.OPEN, common.CLOSED, common.CLOSED, common.OPEN])
    key, diag = common.key_instances([f[1] for f in frames], [f[0] for f in frames], eef, open_, ["a", "b", "c"])
    assert key == [1, 2, 2, 2] and diag["grasped"] == "a" and diag["receiver"] == "b"
    with pytest.raises(ValueError):
        common.key_instances([f[1] for f in frames], [f[0] for f in frames], eef, np.ones(4), ["a", "b", "c"])
