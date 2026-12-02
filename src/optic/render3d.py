"""Raw 3D observations of OPTIC episodes, rendered by exact replay: depth, segmentation and camera parameters.

The demonstrations were recorded with RGB only. This module restores an episode's recorded start exactly, the way the
suite runners restore a case, applies the recorded actions one per 10 Hz step and, at every frame, renders each
requested camera with mujoco.Renderer: metric depth, the geom seen at each pixel, and the camera's intrinsics and
pose. Frame t is rendered before action t, so it lines up with row t of the episode's parquet (`image`,
`wrist_image`, `state`, `actions`). CameraRenderer renders any live simulator the same way (e.g. an evaluation).
The output depends slightly on the OpenGL implementation (edge pixels, sub-millimetre depth: NVIDIA EGL and Mesa's
software renderer llvmpipe differ); render with the same one to reproduce a file bit for bit.

Conventions
  orientation   images are stored like the dataset's `image` and `wrist_image`: the robosuite render rotated by 180
                degrees, which is the camera image mirrored left-right. camera_view() undoes the mirror.
  depth         metres along the optical axis, float32 as rendered.
  geoms         the geoms the dataset images show: visual geoms (MuJoCo geom groups 1 and 2); collision geoms
                (group 0) are hidden, as in the recorded images. ALL_GEOM_GROUPS also shows collision geoms.
  segmentation  the geom id seen at each pixel (int16); -1 where no geom is seen (background, or a site).
                geom_table() maps each geom id to its name, its body, its top-level body and a role.
  roles         robot (arm and mount), gripper, table, arena (floor and walls) and object (every other body: the task
                objects, the basket, cups, receivers, panel, cradle and cable).
  intrinsics    3x3 matrix K from camera coordinates (OpenCV axes: x right, y down, z forward) to stored pixel
                coordinates (u column, v row, pixel centres at integers). The stored image is mirrored, so K[0, 0] < 0.
  extrinsics    4x4 camera-to-world pose (OpenCV axes) at every frame; fixed cameras keep one pose, the wrist camera
                moves with the hand.
A pixel (u, v) with depth d is the world point R @ (d * inv(K) @ [u, v, 1]) + p, with R, p the extrinsics of its
frame (point_cloud()).

Simulator inputs (the suite directory DATA/suiteN; the simulator files under sim/):
  Suite 1  sim/scenes/<scene>.xml, the episode's scene of meta/scenes.jsonl, with its meshes and textures in
           sim/assets/, and the exact pre-action state sim/resets/episode_XXXXXX.npy
  Suite 2  sim/initial_states.parquet: the scene model and the float64 start state of the episode
  Suite 3  meta/scenes.jsonl: scene variant, socket colour order, goal socket, start seed and plug start pose
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Callable, Iterator, Sequence
import xml.etree.ElementTree as ET

import numpy as np

IMAGE_SIZE = 256
WRIST_CAMERA = "robot0_eye_in_hand"
# The dataset's cameras per suite: parquet column -> MuJoCo camera.
DATASET_CAMERAS = {
    1: {"image": "agentview", "wrist_image": WRIST_CAMERA},
    2: {"image": "agentview", "wrist_image": WRIST_CAMERA},
    3: {"image": "panel_closeup", "wrist_image": WRIST_CAMERA},
}
# Geom groups drawn (MuJoCo mjvOption.geomgroup). The policy cameras hide collision geoms (group 0), as robosuite renders
# them; mujoco.Renderer's default draws groups 0-2.
DATASET_GEOM_GROUPS = (0, 1, 1, 0, 0, 0)
ALL_GEOM_GROUPS = (1, 1, 1, 0, 0, 0)
CV_FROM_GL = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes (x right, y up, looking along -z) -> OpenCV axes
ROLES = ("robot", "gripper", "table", "arena", "object")
NOT_OBJECT_PREFIXES = {"robot0_": "robot", "mount0_": "robot", "gripper0_": "gripper", "table": "table",
                       "world": "arena", "floor": "arena"}
REPLAY_STEPS = 400  # environment horizon of a replay (no effect on physics; episodes are shorter)


# ------------------------------------------------------------------------------------------------ cameras

def add_look_at_cameras(xml: str, cameras: dict[str, tuple[Sequence[float], Sequence[float]]],
                        fovy: float = 50) -> str:
    """Add fixed cameras to a MuJoCo model, each given by its position and the point it looks at (world frame).
    Cameras have no mass or joints, so the dynamics are unchanged."""
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    for name, (position, target) in cameras.items():
        p, c = np.array(position, float), np.array(target, float)
        forward = (c - p) / np.linalg.norm(c - p)
        x = np.cross(forward, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(x, forward)
        ET.SubElement(world, "camera", name=name, pos=" ".join(map(str, position)), fovy=f"{fovy:g}",
                      xyaxes=" ".join(f"{v:.6f}" for v in (*x, *y)))
    return ET.tostring(root, encoding="unicode")


def intrinsics(fovy_degrees: float, size: int = IMAGE_SIZE, mirrored: bool = True) -> np.ndarray:
    """K of a square MuJoCo camera render; mirrored (the dataset orientation) flips the sign of K[0, 0]."""
    f = (size / 2) / np.tan(np.deg2rad(fovy_degrees) / 2)
    c = (size - 1) / 2
    return np.array([[-f if mirrored else f, 0, c], [0, f, c], [0, 0, 1]], dtype=np.float64)


def camera_pose(data, camera: int) -> np.ndarray:
    """4x4 camera-to-world pose of a MuJoCo camera in OpenCV axes (from data.cam_xpos / data.cam_xmat)."""
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(data.cam_xmat[camera]).reshape(3, 3) @ CV_FROM_GL
    pose[:3, 3] = data.cam_xpos[camera]
    return pose


def camera_view(image: np.ndarray) -> np.ndarray:
    """One stored (mirrored) frame, (H, W) or (H, W, C), in the camera's own orientation, and back."""
    return np.ascontiguousarray(np.asarray(image)[:, ::-1])


def point_cloud(depth: np.ndarray, K: np.ndarray, pose: np.ndarray, valid: np.ndarray | None = None
                ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """World points of the pixels of one frame with depth > 0 (and valid, if given), and their (row, column)."""
    mask = np.asarray(depth) > 0
    if valid is not None:
        mask &= valid
    v, u = np.nonzero(mask)
    d = np.asarray(depth, dtype=np.float64)[v, u]
    rays = np.linalg.solve(K, np.stack([u, v, np.ones_like(u)]).astype(np.float64))  # (3, N), z = 1
    points = (rays * d).T
    return points @ pose[:3, :3].T + pose[:3, 3], (v, u)


def _root_bodies(model) -> np.ndarray:
    root = np.arange(model.nbody)
    for body in range(1, model.nbody):
        r = body
        while model.body_parentid[r] != 0:
            r = model.body_parentid[r]
        root[body] = r
    return root


def geom_table(model) -> dict[str, np.ndarray]:
    """Per geom id: geom name, body name, top-level body name and role (see the module doc)."""
    import mujoco
    def name(kind, index):
        return mujoco.mj_id2name(model, kind, int(index)) or ""
    root = _root_bodies(model)
    names, bodies, roots, roles = [], [], [], []
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        top = name(mujoco.mjtObj.mjOBJ_BODY, root[body]) if body > 0 else "world"
        role = "arena" if body == 0 else "object"
        for prefix, kind in NOT_OBJECT_PREFIXES.items():
            if body > 0 and top.startswith(prefix):
                role = kind
                break
        if role == "robot" and name(mujoco.mjtObj.mjOBJ_BODY, body).startswith("gripper0_"):
            role = "gripper"
        names.append(name(mujoco.mjtObj.mjOBJ_GEOM, geom))
        bodies.append(name(mujoco.mjtObj.mjOBJ_BODY, body))
        roots.append(top)
        roles.append(role)
    return {"geom_name": np.array(names), "geom_body": np.array(bodies), "geom_root_body": np.array(roots),
            "geom_role": np.array(roles)}


class CameraRenderer:
    """Depth, segmentation and (optionally) RGB of named cameras of a live MuJoCo model, with mujoco.Renderer.
    Outputs are in the dataset orientation (mirrored, see the module doc)."""

    def __init__(self, model, data, cameras: Sequence[str], size: int = IMAGE_SIZE,
                 geom_groups: Sequence[int] = DATASET_GEOM_GROUPS):
        import mujoco
        self.mujoco, self.model, self.data, self.size = mujoco, model, data, size
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = np.asarray(geom_groups, dtype=np.uint8)
        self.ids = {}
        for camera in cameras:
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if index < 0:
                raise ValueError(f"The scene model has no camera {camera!r}")
            self.ids[camera] = index
        self.renderer = mujoco.Renderer(model, size, size)

    def fovy(self, camera: str) -> float:
        return float(self.model.cam_fovy[self.ids[camera]])

    def intrinsics(self, camera: str) -> np.ndarray:
        return intrinsics(self.fovy(camera), self.size)

    def pose(self, camera: str) -> np.ndarray:
        return camera_pose(self.data, self.ids[camera])

    def render(self, camera: str, rgb: bool = False) -> dict[str, np.ndarray]:
        """depth (H, W) float32 metres, segmentation (H, W) int16 geom ids and, with rgb, rgb (H, W, 3) uint8."""
        mj, r = self.mujoco, self.renderer
        r.update_scene(self.data, camera=self.ids[camera], scene_option=self.option)
        out = {}
        if rgb:
            out["rgb"] = r.render().copy()
        r.enable_depth_rendering()
        out["depth"] = r.render().astype(np.float32)
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        geom = (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) & (seg[..., 0] >= 0)
        out["segmentation"] = np.where(geom, seg[..., 0], -1).astype(np.int16)
        return {key: camera_view(value) for key, value in out.items()}

    def close(self) -> None:
        self.renderer.close()


# ------------------------------------------------------------------------------------------------ restore

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_episode(data: Path, episode: int, images: bool = False) -> dict[str, np.ndarray]:
    """Recorded actions (T, 7) and states (T, 8) of an episode (float32) and, with images, its two cameras (uint8)."""
    import pyarrow.parquet as pq
    from optic.dataset import episode_path
    columns = ["actions", "state"] + (["image", "wrist_image"] if images else [])
    table = pq.read_table(episode_path(data, episode), columns=columns)
    out = {key: np.asarray(table.column(key).to_pylist(), dtype=np.float32) for key in ("actions", "state")}
    if images:
        from io import BytesIO
        from PIL import Image
        for key in ("image", "wrist_image"):
            out[key] = np.stack([np.asarray(Image.open(BytesIO(cell["bytes"])).convert("RGB"))
                                 for cell in table.column(key).to_pylist()])
    return out


def set_policy_images(environment, enabled: bool) -> None:
    """Switch robosuite's camera observations on or off. Off saves their rendering; the physics and the sampled
    state do not change. Call it before a restore: every forced observation update advances robosuite's
    observation clocks, so the restore must make exactly the updates the suite runners make."""
    base = environment.env.env
    for name in base._observables:
        if name.endswith("_image"):
            base.modify_observable(observable_name=name, attribute="enabled", modifier=enabled)


class Replay:
    """One restored episode: iterate it to get (t, observation) before each recorded action; the simulator then
    applies action t. model / data are the live MuJoCo structures (renderable at every yielded frame). The observation
    is the 8-D policy state and, with policy_images, the two policy images (robosuite render, dataset orientation)."""

    def __init__(self, environment, raw: dict, cameras: dict[str, str], actions: np.ndarray,
                 policy_images: bool = False):
        self.environment, self.cameras, self.actions = environment, cameras, actions
        self.policy_images = policy_images
        self._observation = self._observe(raw)
        self.sim = environment.env.sim
        self.model, self.data = self.sim.model._model, self.sim.data._data

    def _observe(self, raw: dict) -> dict:
        from optic.policy import observation_state
        observation = {"state": observation_state(raw)}
        if self.policy_images:
            for key, camera in self.cameras.items():
                observation[key] = np.ascontiguousarray(raw[f"{camera}_image"][::-1, ::-1])
        return observation

    def __len__(self) -> int:
        return len(self.actions)

    def __iter__(self) -> Iterator[tuple[int, dict]]:
        observation = self._observation
        for t, action in enumerate(self.actions):
            yield t, observation
            raw, _, _, _ = self.environment.env.step(np.clip(action, -1, 1).astype(np.float32))
            observation = self._observe(raw)


class Replayer:
    """Restores and replays the episodes of one suite directory (DATA/suiteN). sim is the directory that holds the
    simulator files (default DATA/suiteN/sim). A Suite 3 process serves one scene variant (standard, new_colours,
    wide_65mm): the variant patches the scene module for the whole process."""

    def __init__(self, suite: int, data: Path, *, sim: Path | None = None):
        if suite not in DATASET_CAMERAS:
            raise ValueError(f"Unknown suite {suite}")
        from optic.libero import ensure_libero_config
        ensure_libero_config()
        self.suite, self.data = suite, Path(data)
        self.sim_dir = Path(sim) if sim is not None else self.data / "sim"
        self.scenes = {int(row["episode_index"]): row for row in read_jsonl(self.data / "meta/scenes.jsonl")}
        self._environment = None
        self.variant: str | None = None

    def scene(self, episode: int) -> dict:
        if episode not in self.scenes:
            raise KeyError(f"Suite {self.suite} has no episode {episode}")
        return self.scenes[episode]

    @contextmanager
    def replay(self, episode: int, *, extra_cameras: dict | None = None, policy_images: bool = False
               ) -> Iterator[Replay]:
        """Restore an episode (with extra look-at cameras, if given) and yield its Replay."""
        recorded = read_episode(self.data, episode)
        restore = {1: self._restore_suite1, 2: self._restore_suite2, 3: self._restore_suite3}[self.suite]
        environment, raw, own = restore(episode, extra_cameras or {}, policy_images)
        try:
            yield Replay(environment, raw, DATASET_CAMERAS[self.suite], recorded["actions"], policy_images)
        finally:
            if own:
                environment.close()

    def close(self) -> None:
        if self._environment is not None:
            self._environment.close()
            self._environment = None

    def _restore_suite1(self, episode: int, extra: dict, policy_images: bool):
        from optic.suite1 import runner
        if self._environment is None:
            compiler = dict(item.split("=", 1) for item in runner.COLLECTION_COMPILER.split(";") if item)
            self._environment = runner.Suite1Environment(max_native_steps=REPLAY_STEPS, compiler_attributes=compiler)
        environment = self._environment
        set_policy_images(environment, policy_images)
        model = self.sim_dir / "scenes" / f"{self.scene(episode)['scene']}.xml"
        xml = runner.portable_xml(model, self.sim_dir, environment.compiler_attributes)
        if extra:
            xml = add_look_at_cameras(xml, extra)
        environment.env.reset_from_xml_string(xml)
        state = np.load(self.sim_dir / "resets" / f"episode_{episode:06d}.npy", allow_pickle=False).astype(np.float64)
        environment.env.set_init_state(state.copy())
        environment._refresh_controller()
        if not np.array_equal(np.asarray(environment.env.get_sim_state(), dtype=np.float64), state):
            raise RuntimeError(f"Exact reset failed: Suite 1 episode {episode}")
        return environment, environment.env.env._get_observations(force_update=True), False

    def _restore_suite2(self, episode: int, extra: dict, policy_images: bool):
        from optic.suite2 import reset, runner
        if self._environment is None:
            # The environment reads sim/initial_states.parquet under its data directory.
            if self.sim_dir.name != "sim":
                raise ValueError("Suite 2: the simulator directory must be named sim")
            self._environment = runner.Suite2Environment(self.sim_dir.parent, max_native_steps=REPLAY_STEPS)
        environment = self._environment
        set_policy_images(environment, policy_images)
        xml, state = environment._initialization(episode)
        if extra:
            xml = add_look_at_cameras(xml, extra)
        return environment, reset.restore(environment.env, xml, state), False

    def _restore_suite3(self, episode: int, extra: dict, policy_images: bool):
        from optic.suite2.reset import restore
        from optic.suite3 import ood_variants, runner
        row = self.scene(episode)
        variant = row["scene_variant"]
        if self.variant not in (None, variant):
            raise RuntimeError(f"This process replays Suite 3 {self.variant} scenes; episode {episode} is {variant}")
        ood_variants.apply(None if variant == "standard" else variant)
        self.variant = variant
        environment = runner.Suite3Environment(max_native_steps=REPLAY_STEPS)
        set_policy_images(environment, policy_images)
        # Suite3Environment.reset without its policy observation (which needs the camera observations).
        task, start = environment.env.env, row["initialization"]
        task.configure_episode(port_order=row["port_order"], target_lane=row["target_lane"], cable_lane=1,
                               seed=row["start_seed"])
        task.configure_start_pose((*start["connector_root_xyz"][:2], start["yaw_radians"]))
        environment.env.reset()
        if environment.env.check_success():
            raise RuntimeError(f"Suite 3 episode {episode}: the plug is inserted before the first action")
        if extra:
            state = np.asarray(environment.env.get_sim_state(), dtype=np.float64).copy()
            restore(environment.env, add_look_at_cameras(environment.env.sim.model.get_xml(), extra), state)
        return environment, environment.env.env._get_observations(force_update=True), True


# ------------------------------------------------------------------------------------------------ render

def render_episode(replayer: Replayer, episode: int, cameras: dict[str, str] | None = None, *,
                   extra_cameras: dict | None = None, rgb: Sequence[str] = (), frames: Sequence[int] | None = None,
                   observation_images: bool = False, geom_groups: Sequence[int] = DATASET_GEOM_GROUPS,
                   on_frame: Callable[[int, Replay], None] | None = None) -> dict[str, np.ndarray]:
    """Replay an episode and render it. cameras maps an output name to a MuJoCo camera (default: the suite's two
    dataset cameras, named like the parquet columns); extra_cameras adds look-at cameras to the scene (name ->
    (position, target)), which cameras may then name. rgb lists output names that also get a rendered RGB image.
    frames limits rendering to those frame indices (default: every frame). observation_images keeps the policy
    images of the replay (robosuite render, dataset orientation) for comparison with the recorded ones. geom_groups
    selects the drawn geoms (default: those of the dataset images).
    on_frame(t, replay) is called at every frame before rendering (replay.model / replay.data: the live state).

    Returns, per output name C: C_depth (N, H, W) float32, C_segmentation (N, H, W) int16, C_extrinsics (N, 4, 4),
    C_intrinsics (3, 3), C_fovy, and C_rgb (N, H, W, 3) if requested; frame_index (N,); state_replayed (T, 8), the
    8-D state of the replay at every frame; the geom table (geom_name, geom_body, geom_root_body, geom_role)."""
    cameras = dict(DATASET_CAMERAS[replayer.suite] if cameras is None else cameras)
    wanted = None if frames is None else set(int(t) for t in frames)
    out: dict[str, list] = {f"{name}_{kind}": [] for name in cameras
                            for kind in ("depth", "segmentation", "extrinsics") + (("rgb",) if name in rgb else ())}
    out["frame_index"], states = [], []
    if observation_images:
        out["observation_image"], out["observation_wrist_image"] = [], []
    with replayer.replay(episode, extra_cameras=extra_cameras, policy_images=observation_images) as replay:
        renderer = CameraRenderer(replay.model, replay.data, sorted(set(cameras.values())), geom_groups=geom_groups)
        try:
            fixed = {name: {"intrinsics": renderer.intrinsics(camera), "fovy": np.float64(renderer.fovy(camera))}
                     for name, camera in cameras.items()}
            table = geom_table(replay.model)
            for t, observation in replay:
                states.append(np.asarray(observation["state"], dtype=np.float32))
                if on_frame is not None:
                    on_frame(t, replay)
                if wanted is not None and t not in wanted:
                    continue
                out["frame_index"].append(t)
                if observation_images:
                    out["observation_image"].append(observation["image"])
                    out["observation_wrist_image"].append(observation["wrist_image"])
                for name, camera in cameras.items():
                    frame = renderer.render(camera, rgb=name in rgb)
                    for kind, value in frame.items():
                        out[f"{name}_{kind}"].append(value)
                    out[f"{name}_extrinsics"].append(renderer.pose(camera))
        finally:
            renderer.close()
    result = {key: np.stack(value) if value else np.zeros((0,)) for key, value in out.items()}
    result["frame_index"] = np.asarray(out["frame_index"], dtype=np.int64)
    result["state_replayed"] = np.stack(states)
    for name, values in fixed.items():
        result[f"{name}_intrinsics"], result[f"{name}_fovy"] = values["intrinsics"], values["fovy"]
    result.update(table)
    return result


# ------------------------------------------------------------------------------------------------ storage

DEPTH_FORMATS = ("float32", "float16", "uint16_mm")
MM_INVALID = 0  # uint16_mm: 0 marks a pixel without depth (nothing seen, or beyond 65.534 m)


def encode_depth(depth: np.ndarray, fmt: str) -> np.ndarray:
    if fmt == "float32":
        return np.asarray(depth, dtype=np.float32)
    if fmt == "float16":
        return np.asarray(depth, dtype=np.float16)
    if fmt == "uint16_mm":
        mm = np.rint(np.asarray(depth, dtype=np.float64) * 1000)
        return np.where((mm > 0) & (mm < 65535), mm, MM_INVALID).astype(np.uint16)
    raise ValueError(f"Unknown depth format {fmt!r}; one of {DEPTH_FORMATS}")


def decode_depth(depth: np.ndarray) -> np.ndarray:
    """Depth in metres (float32) from any stored format (uint16 is millimetres, 0 = no depth)."""
    depth = np.asarray(depth)
    if depth.dtype == np.uint16:
        return depth.astype(np.float32) / 1000
    return depth.astype(np.float32)


def save_episode(path: Path, result: dict[str, np.ndarray], *, depth: str = "float32",
                 keep: Sequence[str] | None = None) -> int:
    """Write one episode's arrays to a compressed npz (depth arrays in the given format); returns its size in bytes.
    keep limits the written keys (default: all except the observation images)."""
    arrays = {}
    for key, value in result.items():
        if (keep is not None and key not in keep) or (keep is None and key.startswith("observation_")):
            continue
        arrays[key] = encode_depth(value, depth) if key.endswith("_depth") else value
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return path.stat().st_size


def episode_file(root: Path, episode: int, chunk: int = 1000) -> Path:
    """suiteN/3d/chunk-XXX/episode_XXXXXX.npz, the layout of the parquet files."""
    return Path(root) / f"chunk-{episode // chunk:03d}" / f"episode_{episode:06d}.npz"
