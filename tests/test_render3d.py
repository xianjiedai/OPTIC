"""optic.render3d: camera conventions, geom roles, added cameras and depth storage on small MuJoCo models; no dataset.
The rendering test needs an offscreen OpenGL context (MUJOCO_GL=egl or osmesa) and is skipped without one."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
mujoco = pytest.importorskip("mujoco")

from optic import render3d as r3  # noqa: E402

SCENE = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1" group="1"/>
    <camera name="top" pos="0 0 1.5" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <body name="robot0_base" pos="-1 0 0.1">
      <geom name="robot0_link" type="box" size="0.05 0.05 0.05" group="1"/>
      <body name="gripper0_hand" pos="0 0 0.2"><geom name="gripper0_pad" type="box" size="0.02 0.02 0.02" group="1"/></body>
    </body>
    <body name="table" pos="1 1 0.05"><geom name="table_top" type="box" size="0.1 0.1 0.05" group="1"/></body>
    <body name="cup_1_main" pos="0.3 0 0.1">
      <freejoint/>
      <geom name="cup_1_visual" type="box" size="0.05 0.05 0.1" group="1"/>
      <geom name="cup_1_collision" type="box" size="0.07 0.07 0.1" group="0" rgba="1 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def model_and_data(xml: str = SCENE):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def project(points: np.ndarray, K: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points -> (stored pixel (u, v), depth) with K and camera-to-world pose."""
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    pixel = camera @ K.T
    return pixel[:, :2] / pixel[:, 2:], camera[:, 2]


def test_intrinsics_mirror_and_principal_point():
    K = r3.intrinsics(45.0, 256)
    f = 128 / np.tan(np.deg2rad(22.5))
    np.testing.assert_allclose(K, [[-f, 0, 127.5], [0, f, 127.5], [0, 0, 1]])
    assert r3.intrinsics(45.0, 256, mirrored=False)[0, 0] == pytest.approx(f)


def test_camera_pose_is_opencv_and_matches_mujoco_camera_frame():
    model, data = model_and_data()
    pose = r3.camera_pose(data, 0)
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1.0)
    # The top camera looks straight down: the optical axis (OpenCV +z) is world -z, image rows (+y) run along world -y.
    np.testing.assert_allclose(pose[:3, 2], [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(pose[:3, 1], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(pose[:3, 3], [0, 0, 1.5])


def test_point_cloud_inverts_projection():
    model, data = model_and_data()
    K, pose = r3.intrinsics(45.0), r3.camera_pose(data, 0)
    rng = np.random.default_rng(0)
    points = np.c_[rng.uniform(-0.4, 0.4, (50, 2)), rng.uniform(0.0, 0.3, 50)]
    pixel, depth = project(points, K, pose)
    # Back-project the exact (sub-pixel) projections: one "image" per point.
    for (u, v), d, p in zip(pixel, depth, points):
        image = np.zeros((1, 1))
        image[0, 0] = d
        shifted = K.copy()
        shifted[0, 2] -= u
        shifted[1, 2] -= v  # pixel (u, v) becomes pixel (0, 0)
        world, _ = r3.point_cloud(image, shifted, pose)
        np.testing.assert_allclose(world[0], p, atol=1e-9)


def test_mirrored_intrinsics_put_world_left_right_as_stored():
    model, data = model_and_data()
    K, pose = r3.intrinsics(45.0), r3.camera_pose(data, 0)
    # World +x is the camera's image right (OpenCV +x); the stored image is mirrored, so +x lands left of centre.
    pixels, _ = project(np.array([[0.2, 0, 0.0], [-0.2, 0, 0.0]]), K, pose)
    assert pixels[0, 0] < 127.5 < pixels[1, 0]


def test_geom_table_roles():
    model, _ = model_and_data()
    table = r3.geom_table(model)
    role = dict(zip(table["geom_name"], table["geom_role"]))
    assert role == {"floor": "arena", "robot0_link": "robot", "gripper0_pad": "gripper", "table_top": "table",
                    "cup_1_visual": "object", "cup_1_collision": "object"}
    root = dict(zip(table["geom_name"], table["geom_root_body"]))
    assert root["gripper0_pad"] == "robot0_base" and root["floor"] == "world"


def test_added_look_at_camera_points_at_target_and_keeps_dynamics():
    xml = r3.add_look_at_cameras(SCENE, {"side": ((1.0, 1.0, 1.0), (0.3, 0.0, 0.1))})
    before, (model, data) = model_and_data(), model_and_data(xml)
    assert (model.nq, model.nv, model.nbody, model.ngeom) == (before[0].nq, before[0].nv, before[0].nbody,
                                                               before[0].ngeom)
    np.testing.assert_array_equal(model.body_mass, before[0].body_mass)
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
    pose = r3.camera_pose(data, camera)
    direction = np.array([0.3, 0.0, 0.1]) - np.array([1.0, 1.0, 1.0])
    np.testing.assert_allclose(pose[:3, 2], direction / np.linalg.norm(direction), atol=1e-5)
    assert model.cam_fovy[camera] == 50


@pytest.mark.parametrize("fmt", r3.DEPTH_FORMATS)
def test_depth_formats_round_trip(fmt):
    depth = np.array([[0.0, 0.25, 1.2345], [3.5, 70.0, 0.0004]], dtype=np.float32)
    decoded = r3.decode_depth(r3.encode_depth(depth, fmt))
    tolerance = {"float32": 0, "float16": 2e-3, "uint16_mm": 5e-4}[fmt]
    valid = (depth > 0.001) & (depth < 65)
    np.testing.assert_allclose(decoded[valid], depth[valid], atol=tolerance, rtol=tolerance and 1e-3)
    if fmt == "uint16_mm":
        assert decoded[1, 1] == 0 and decoded[0, 0] == 0  # beyond the range, or no depth: 0


def test_save_episode_layout(tmp_path):
    path = r3.episode_file(tmp_path / "3d", 1234)
    assert path == tmp_path / "3d/chunk-001/episode_001234.npz"
    result = {"image_depth": np.full((2, 4, 4), 1.5, np.float32), "frame_index": np.arange(2),
              "observation_image": np.zeros((2, 4, 4, 3), np.uint8), "geom_role": np.array(["robot", "object"])}
    r3.save_episode(path, result, depth="float16")
    with np.load(path) as z:
        assert set(z.files) == {"image_depth", "frame_index", "geom_role"}
        assert z["image_depth"].dtype == np.float16 and z["geom_role"].tolist() == ["robot", "object"]


def _renderer_or_skip(model, data, **kwargs):
    try:
        return r3.CameraRenderer(model, data, ["top"], size=64, **kwargs)
    except Exception as error:  # no offscreen OpenGL context on this machine
        pytest.skip(f"offscreen rendering unavailable: {error}")


def test_render_depth_segmentation_and_geom_groups():
    model, data = model_and_data()
    renderer = _renderer_or_skip(model, data)
    try:
        frame = renderer.render("top")
        K, pose = renderer.intrinsics("top"), renderer.pose("top")
    finally:
        renderer.close()
    names = r3.geom_table(model)["geom_name"]
    seg, depth = frame["segmentation"], frame["depth"]
    assert seg.dtype == np.int16 and depth.dtype == np.float32 and depth.shape == (64, 64)
    # The cup's top face at z = 0.2 projects where K and the pose say; its visual geom is drawn, not the collision one.
    pixels, d = project(np.array([[0.3, 0.0, 0.2]]), K, pose)
    column, row = (int(round(x)) for x in pixels[0])
    assert names[seg[row, column]] == "cup_1_visual"
    assert depth[row, column] == pytest.approx(d[0], abs=2e-3)
    assert "cup_1_collision" not in set(names[np.unique(seg[seg >= 0])])
    # Far from the cup the floor is seen; depth is along the optical axis, so the whole floor is 1.5 m away.
    assert names[seg[2, 2]] == "floor" and depth[2, 2] == pytest.approx(1.5, abs=2e-3)
    # Back-projected cup pixels lie on the cup (its top face and the side facing the camera).
    points, _ = r3.point_cloud(depth, K, pose, valid=names[np.clip(seg, 0, None)] == "cup_1_visual")
    assert len(points) > 10
    assert np.all(np.abs(points[:, :2] - [0.3, 0.0]).max(1) < 0.052) and np.all(points[:, 2] < 0.202)
    renderer = _renderer_or_skip(model, data, geom_groups=r3.ALL_GEOM_GROUPS)
    try:
        everything = renderer.render("top")
    finally:
        renderer.close()
    assert "cup_1_collision" in set(names[np.unique(everything["segmentation"][everything["segmentation"] >= 0])])
