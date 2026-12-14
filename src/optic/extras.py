"""Observation extras: inputs beyond the two policy cameras and the 8-D state that a policy server may ask for.

A server declares them in its ready file, {"port": N, "extras": {...}}; a ready file without "extras" changes nothing
(the policy then receives the standard observation only). All keys are optional:

  instruction    true: the reset request carries "instruction", the target scene's instruction from the dataset's
                 meta/scenes.jsonl
  cameras        {camera: [images]}: every predict request carries renders of these MuJoCo cameras of the live
                 simulator; images are any of "rgb", "depth", "segmentation"
  camera_size    side of the square renders in pixels (default 256)
  geom_groups    the six MuJoCo geom-group flags drawn (default [0, 1, 1, 0, 0, 0]: the visual geoms, as the policy
                 images; [1, 1, 1, 0, 0, 0] also draws the collision geoms)
  add_cameras    {name: {"position": [x, y, z], "look_at": [x, y, z], "fovy": degrees (default 50)}}: fixed cameras
                 added to every target scene (world frame); "cameras" may then name them. Cameras have no mass or
                 joints and leave the dynamics unchanged
  geoms          true: the first predict request after each reset carries the scene's geom table
  sites          [site]: every predict request carries the world pose of these MuJoCo sites (e.g.
                 "gripper0_grip_site", the gripper's grasp point)

Extras of a predict request (observation["extras"]):
  cameras   {camera: {"rgb": A, "depth": A, "segmentation": A, "fovy": f, "intrinsics": 3x3, "extrinsics": 4x4}}
            rgb (H, W, 3) uint8; depth (H, W) float32, metres along the optical axis; segmentation (H, W) int16, the
            geom id seen at each pixel, -1 where none. Images are stored like the policy images (rotated by 180
            degrees from the simulator's render, i.e. mirrored left-right), with the conventions of the raw 3D data
            (docs/raw_3d.md, optic.render3d): intrinsics K (K[0, 0] < 0 because of the mirror) and extrinsics, the
            camera-to-world pose in OpenCV axes, whose rotation is MuJoCo's cam_xmat with its y and z columns negated.
  sites     {site: {"position": [3], "rotation": 3x3}}: MuJoCo site_xpos and site_xmat (float64)
  geoms     {"geom_name", "geom_body", "geom_root_body", "geom_role", "geom_group"}: one entry per geom id, as the geom
            table of the raw 3D data, plus its geom group
A is an array encoded as the base64 text of its .npy file (encode_array / decode_array). Floats are JSON numbers
(float64 values round-trip exactly).

A predict reply may hold "render_next": false: the next predict request then carries no camera renders (sites and
the geom table are unaffected). Renders are slow (with a software renderer, about as long as a physics step per
camera); a policy that re-plans every few steps can skip the others. The first predict request after a reset always
carries them.

Extras are read from the live simulator between steps; they never change its state. The renders depend on the
OpenGL implementation of the runner process (MUJOCO_GL=egl; see docs/evaluation.md).
"""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np

KEYS = ("instruction", "cameras", "camera_size", "geom_groups", "add_cameras", "geoms", "sites")
IMAGES = ("rgb", "depth", "segmentation")
ADDED_CAMERA_KEYS = ("position", "look_at", "fovy")
DEFAULT_SIZE = 256
DEFAULT_GEOM_GROUPS = (0, 1, 1, 0, 0, 0)
DEFAULT_FOVY = 50.0
CV_FROM_GL_COLUMNS = np.array([1.0, -1.0, -1.0])  # MuJoCo camera axes (x right, y up, looking along -z) -> OpenCV


def encode_array(array: np.ndarray) -> str:
    """An array as the base64 text of its .npy file."""
    stream = BytesIO()
    np.save(stream, np.asarray(array), allow_pickle=False)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def decode_array(text: str) -> np.ndarray:
    return np.load(BytesIO(base64.b64decode(text)), allow_pickle=False)


def _point(value, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3 or \
            not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise ValueError(f"extras: {name} must be three numbers")
    return list(value)


def validate(declaration: dict) -> dict:
    """The declaration with its defaults filled in; ValueError for an unknown key or a malformed value."""
    if not isinstance(declaration, dict):
        raise ValueError("extras must be a JSON object")
    unknown = sorted(set(declaration) - set(KEYS))
    if unknown:
        raise ValueError(f"extras: unknown keys {unknown}; known keys are {list(KEYS)}")
    spec = {"instruction": declaration.get("instruction", False), "geoms": declaration.get("geoms", False)}
    for key in ("instruction", "geoms"):
        if not isinstance(spec[key], bool):
            raise ValueError(f"extras: {key} must be true or false")
    cameras = declaration.get("cameras", {})
    if not isinstance(cameras, dict) or not all(
            isinstance(images, list) and images and set(images) <= set(IMAGES) and len(set(images)) == len(images)
            for images in cameras.values()):
        raise ValueError(f"extras: cameras must map each camera to a list of {list(IMAGES)}")
    spec["cameras"] = {str(camera): list(images) for camera, images in cameras.items()}
    size = declaration.get("camera_size", DEFAULT_SIZE)
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 2048:
        raise ValueError("extras: camera_size must be an integer from 1 to 2048")
    spec["camera_size"] = size
    groups = declaration.get("geom_groups", list(DEFAULT_GEOM_GROUPS))
    if not isinstance(groups, list) or len(groups) != 6 or any(g not in (0, 1) or isinstance(g, bool) for g in groups):
        raise ValueError("extras: geom_groups must be six flags, 0 or 1")
    spec["geom_groups"] = list(groups)
    added = declaration.get("add_cameras", {})
    if not isinstance(added, dict):
        raise ValueError("extras: add_cameras must map names to {position, look_at, fovy}")
    spec["add_cameras"] = {}
    for name, camera in added.items():
        if not isinstance(camera, dict) or not {"position", "look_at"} <= set(camera) <= set(ADDED_CAMERA_KEYS):
            raise ValueError(f"extras: add_cameras[{name!r}] needs position and look_at (and optionally fovy)")
        position, target = _point(camera["position"], "position"), _point(camera["look_at"], "look_at")
        fovy = camera.get("fovy", DEFAULT_FOVY)
        if not isinstance(fovy, (int, float)) or isinstance(fovy, bool) or not 0 < fovy < 180:
            raise ValueError(f"extras: add_cameras[{name!r}] fovy must be in (0, 180) degrees")
        if np.allclose(position, target):
            raise ValueError(f"extras: add_cameras[{name!r}] looks at its own position")
        spec["add_cameras"][str(name)] = {"position": position, "look_at": target, "fovy": fovy}
    sites = declaration.get("sites", [])
    if not isinstance(sites, list) or not all(isinstance(s, str) for s in sites) or len(set(sites)) != len(sites):
        raise ValueError("extras: sites must be a list of site names")
    spec["sites"] = list(sites)
    return spec


def read_declaration(path: Path) -> dict | None:
    """The "extras" of a server's ready file, or None if it declares none."""
    ready = json.loads(Path(path).read_text())
    return ready.get("extras")


_INSTRUCTIONS: dict[Path, dict[int, str]] = {}


def scene_instruction(data: Path, episode: int) -> str:
    """The instruction of an episode's scene, from the suite directory's meta/scenes.jsonl."""
    path = (Path(data) / "meta/scenes.jsonl").resolve()
    if path not in _INSTRUCTIONS:
        rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
        _INSTRUCTIONS[path] = {int(row["episode_index"]): row["instruction"] for row in rows}
    return _INSTRUCTIONS[path][int(episode)]


class ObservationExtras:
    """The runner side of a server's declaration: adds the requested cameras to the scene models, reads the extras of
    each predict request from the live simulator and follows the server's render_next replies."""

    def __init__(self, declaration: dict):
        self.spec = validate(declaration)
        self.instruction = self.spec["instruction"]
        self._sim = self._model = self._data = self._renderer = None
        self._sites: dict[str, int] = {}
        self._render_next, self._geoms_due = True, False

    @classmethod
    def from_ready_file(cls, path: Path) -> "ObservationExtras | None":
        declaration = read_declaration(path)
        return None if declaration is None else cls(declaration)

    # -- scene models ----------------------------------------------------------------------------------------------
    @property
    def adds_cameras(self) -> bool:
        return bool(self.spec["add_cameras"])

    def scene_xml(self, xml: str) -> str:
        """A scene model with the declared cameras added (unchanged when none are declared)."""
        if not self.adds_cameras:
            return xml
        from optic.render3d import add_look_at_cameras
        groups: dict[float, dict] = {}
        for name, camera in self.spec["add_cameras"].items():
            groups.setdefault(camera["fovy"], {})[name] = (camera["position"], camera["look_at"])
        for fovy, cameras in groups.items():
            xml = add_look_at_cameras(xml, cameras, fovy=fovy)
        return xml

    # -- per rollout -----------------------------------------------------------------------------------------------
    def start(self, sim) -> None:
        """Bind the simulator of a rollout after its reset; the first predict request carries every extra."""
        import mujoco
        self._render_next, self._geoms_due = True, self.spec["geoms"]
        if sim is self._sim and sim.model._model is self._model:
            return
        self._close_renderer()
        self._sim, self._model, self._data = sim, sim.model._model, sim.data._data
        model = self._model
        self._sites = {site: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site) for site in self.spec["sites"]}
        missing = [site for site, index in self._sites.items() if index < 0]
        if missing:
            raise ValueError(f"extras: the scene has no site {missing}")
        if any("segmentation" in images for images in self.spec["cameras"].values()) and \
                model.ngeom > np.iinfo(np.int16).max:
            raise ValueError("extras: too many geoms for int16 segmentation")
        if self.spec["cameras"]:
            from optic.render3d import CameraRenderer
            self._renderer = CameraRenderer(model, self._data, sorted(self.spec["cameras"]),
                                            size=self.spec["camera_size"], geom_groups=self.spec["geom_groups"])
            self._restore_context()

    def collect(self) -> dict:
        """The extras of the next predict request, read from the live simulator."""
        if not (self.spec["cameras"] or self.spec["sites"] or self.spec["geoms"]):
            return {}
        if self._sim is None:
            raise RuntimeError("extras: start() was not called after the reset")
        model, data = self._model, self._data
        out: dict = {}
        if self.spec["cameras"] and self._render_next:
            from optic.render3d import intrinsics
            size, cameras = self.spec["camera_size"], {}
            for camera, images in self.spec["cameras"].items():
                frame = self._renderer.render(camera, rgb="rgb" in images)
                index = self._renderer.ids[camera]
                pose = np.eye(4)
                pose[:3, :3] = np.asarray(data.cam_xmat[index]).reshape(3, 3) * CV_FROM_GL_COLUMNS
                pose[:3, 3] = data.cam_xpos[index]
                fovy = float(model.cam_fovy[index])
                cameras[camera] = {**{image: encode_array(frame[image]) for image in images},
                                   "fovy": fovy, "intrinsics": intrinsics(fovy, size).tolist(),
                                   "extrinsics": pose.tolist()}
            self._restore_context()
            out["cameras"] = cameras
        if self._sites:
            out["sites"] = {site: {"position": np.asarray(data.site_xpos[index], dtype=np.float64).tolist(),
                                   "rotation": np.asarray(data.site_xmat[index], dtype=np.float64)
                                   .reshape(3, 3).tolist()} for site, index in self._sites.items()}
        if self._geoms_due:
            from optic.render3d import geom_table
            out["geoms"] = {key: value.tolist() for key, value in geom_table(model).items()}
            out["geoms"]["geom_group"] = np.asarray(model.geom_group).astype(int).tolist()
            self._geoms_due = False
        return out

    def update(self, reply: dict) -> None:
        """Follow a predict reply: "render_next": false skips the camera renders of the next request."""
        value = reply.get("render_next", True)
        if not isinstance(value, bool):
            raise ValueError("render_next must be true or false")
        self._render_next = value

    # -- OpenGL ----------------------------------------------------------------------------------------------------
    def _restore_context(self) -> None:
        """Rendering makes the renderer's own OpenGL context current; make the simulator's offscreen context (the
        policy images) current again."""
        context = getattr(self._sim, "_render_context_offscreen", None)
        if context is not None:
            context.gl_ctx.make_current()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._restore_context()  # nothing to restore once the simulator is freed

    def close(self) -> None:
        """Release the renderer (before the environment is closed)."""
        self._close_renderer()
        self._sim = self._model = self._data = None
        self._sites = {}
