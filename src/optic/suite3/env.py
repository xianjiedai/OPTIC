"""LIBERO task: insert one neutral flexible DC plug into a selected port.

The three physical sockets have identical geometry. Their visible color order,
the goal port, and the cable's start lane can be fixed before reset for a
deterministic dataset split. The goal is not encoded on the plug or cable.
These labels are held by the environment for evaluation; object-state
observables are excluded from policy input.
"""

from __future__ import annotations

import itertools
from pathlib import Path
import re

from libero.libero.envs.base_object import register_object
from libero.libero.envs.bddl_base_domain import TASK_MAPPING
from libero.libero.envs.bddl_base_domain import register_problem
from libero.libero.envs.predicates import VALIDATE_PREDICATE_FN_DICT
import libero.libero.envs.problems.libero_tabletop_manipulation  # noqa: F401
from libero.libero.envs.regions import REGION_SAMPLERS
from libero.libero.envs.regions.workspace_region_sampler import TableRegionSampler
import numpy as np
from robosuite.models.objects import MujocoXMLObject

from optic.suite3.build_assets import CABLE_SEGMENTS
from optic.suite3.build_assets import PORT_LANES
from optic.suite3.build_assets import RIM_SEGMENTS
from optic.suite3.geometry import is_inserted
from optic.suite3.start_regions import CIRCLE_CENTERS, START_REGION_MANIFEST
from optic.suite3.start_regions import horizontal_connector_quaternion, sample_start, validate_start


ASSET_DIR = Path(__file__).resolve().parent / "assets"
PLUG_NAME = "color_cable_1"
PANEL_NAME = "color_panel_1"
CRADLE_NAME = "pickup_cradle_1"
# cable_lane identifies one of the three nearby start disks.
CABLE_LANES = tuple(range(len(CIRCLE_CENTERS)))
COLORS = "RGB"
# Upright start disk of the plug (connector root, world XY).
UPRIGHT_START_CENTER = (-0.250, 0.0)  # far enough from the robot base for the elbow (J4) to lift without reaching its limit
UPRIGHT_START_RADIUS_M = 0.010
UPRIGHT_MAX_YAW_RAD = float(np.deg2rad(3.0))
PORT_ORDERS = tuple("".join(colors) for colors in itertools.permutations(COLORS))
COLOR_RGBA = {
    "R": (0.90, 0.12, 0.10, 1.0),
    "G": (0.12, 0.78, 0.22, 1.0),
    "B": (0.09, 0.32, 0.95, 1.0),
}


class _ColorAsset(MujocoXMLObject):
    asset_filename: str

    def __init__(self, name: str, joints: list[dict[str, str]] | None) -> None:
        super().__init__(
            str(ASSET_DIR / self.asset_filename),
            name=name,
            joints=joints,
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "_".join(re.sub(r"([A-Z0-9])", r" \1", type(self).__name__).split()).lower()
        self.rotation = {"y": (-np.pi / 2, -np.pi / 2), "z": (-0.10, 0.10)}
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class ColorCable(_ColorAsset):
    asset_filename = "dc_color_cable.xml"

    def __init__(self, name: str) -> None:
        super().__init__(name, joints=[{"type": "free", "damping": "0.001"}])


@register_object
class ColorPanel(_ColorAsset):
    asset_filename = "color_panel.xml"

    def __init__(self, name: str, joints: None = None) -> None:
        super().__init__(name, joints=joints)


@register_object
class PickupCradle(_ColorAsset):
    """Table-mounted tray under the start disk; independent of the panel pose."""

    asset_filename = "pickup_cradle.xml"

    def __init__(self, name: str, joints: None = None) -> None:
        super().__init__(name, joints=joints)


class ColorCableTableSampler(TableRegionSampler):
    """Put the cable handle on the table with its cord pointing away."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            z_offset=-0.005,
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=False,
            **kwargs,
        )

    def _sample_quat(self) -> np.ndarray:
        pitch = np.random.uniform(*self.rotation["y"])
        yaw = np.random.uniform(*self.rotation["z"])
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
        return np.array([cy * cp, -sy * sp, cy * sp, sy * cp])


class ColorPluggedPredicate:
    def __call__(self, plug_state, panel_state) -> bool:
        if plug_state.env is not panel_state.env:
            return False
        return plug_state.env.is_plugged(plug_state.object_name, panel_state.object_name)


VALIDATE_PREDICATE_FN_DICT["colorplugged"] = ColorPluggedPredicate()
REGION_SAMPLERS["libero_color_cable_matching"] = {"table": ColorCableTableSampler}


@register_problem
class Libero_Color_Cable_Matching(TASK_MAPPING["libero_tabletop_manipulation"]):  # noqa: N801
    """One neutral flexible cable and a compact three-port panel."""

    def __init__(self, bddl_file_name: str, *args, **kwargs) -> None:
        self._requested_episode: tuple[str, int, int] | None = None
        self.episode_seed: int | None = None
        self.port_order: str = "RGB"
        self.cable_lane: int = 0
        self.target_lane: int = 0
        if kwargs.get("use_object_obs", False):
            raise ValueError("Color cable evaluation requires use_object_obs=False to prevent pose-label leakage")
        kwargs["use_object_obs"] = False
        super().__init__(bddl_file_name, *args, **kwargs)

    def configure_episode(
        self,
        *,
        port_order: str,
        target_lane: int,
        cable_lane: int,
        seed: int | None = None,
    ) -> None:
        """Fix one condition before ``reset``; labels never enter observations.

        ``port_order`` is left-to-right in the recorded policy image, e.g.
        ``RGB``. Raw simulator renders appear mirrored from this view.
        ``target_lane`` is the goal port index 0 (left), 1, or 2 (right).
        ``cable_lane`` is the sampling circle ID 0, 1, or 2; it is independent
        of the target socket's left/middle/right position.
        If ``seed`` is given, it seeds the underlying LIBERO random generator.
        Changing only ``target_lane`` does not alter the initial scene.
        """
        order = port_order.upper()
        if order not in PORT_ORDERS:
            raise ValueError(f"port_order must be a permutation of RGB, got {port_order!r}")
        if target_lane not in range(len(PORT_LANES)):
            raise ValueError(f"target_lane must be 0, 1, or 2, got {target_lane!r}")
        if cable_lane not in range(len(CABLE_LANES)):
            raise ValueError(f"cable_lane must be 0, 1, or 2, got {cable_lane!r}")
        self._requested_episode = (order, int(target_lane), int(cable_lane))
        self._start_pose = None
        self.episode_seed = int(seed) if seed is not None else None
        if seed is not None:
            self.seed(int(seed))

    @property
    def target_color(self) -> str:
        """Color of the selected socket, for trial metadata only."""
        return self.port_order[self.target_lane]

    def clear_episode_configuration(self) -> None:
        """Let future resets draw all three condition variables at random."""
        self._requested_episode = None
        self.episode_seed = None
        self._start_pose = None

    def configure_start_pose(self, pose: tuple[float, float, float]) -> None:
        """Start the next reset at this exact (x, y, yaw) inside the start disk (restores a recorded start)."""
        if self._requested_episode is None:
            raise ValueError("Configure the episode before a start pose")
        x, y, yaw = (float(value) for value in pose)
        if np.hypot(x - UPRIGHT_START_CENTER[0], y - UPRIGHT_START_CENTER[1]) > UPRIGHT_START_RADIUS_M + 1e-9:
            raise ValueError("Start pose lies outside the start disk")
        if abs(yaw) > UPRIGHT_MAX_YAW_RAD + 1e-9:
            raise ValueError("Start yaw lies outside the yaw range")
        self._start_pose = (x, y, yaw)

    @staticmethod
    def port_entry_site(lane: int) -> str:
        if lane not in range(len(PORT_LANES)):
            raise ValueError(f"invalid lane {lane}")
        return f"{PANEL_NAME}_port_{lane}_entry"

    @staticmethod
    def port_bottom_site(lane: int) -> str:
        if lane not in range(len(PORT_LANES)):
            raise ValueError(f"invalid lane {lane}")
        return f"{PANEL_NAME}_port_{lane}_bottom"

    def _setup_observables(self):
        # Vendored LIBERO builds its sensors assuming object observations are
        # enabled. Build them first, then remove every object-state modality.
        requested_object_obs = self.use_object_obs
        self.use_object_obs = True
        try:
            observables = super()._setup_observables()
        finally:
            self.use_object_obs = requested_object_obs
        if not requested_object_obs:
            for name in [name for name, value in observables.items() if value.modality == "object"]:
                del observables[name]
        return observables

    def _load_fixtures_in_arena(self, mujoco_arena) -> None:
        self.z_offset = 0.0
        super()._load_fixtures_in_arena(mujoco_arena)

    def _setup_camera(self, mujoco_arena) -> None:
        super()._setup_camera(mujoco_arena)
        from scipy.spatial.transform import Rotation
        def camera(name, position, target, fovy):
            position, target = np.array(position), np.array(target)
            z = position - target; z /= np.linalg.norm(z)
            x = np.cross(np.array([0.,0.,1.]), z); x /= np.linalg.norm(x)
            y = np.cross(z, x)
            q = Rotation.from_matrix(np.column_stack([x,y,z])).as_quat()
            mujoco_arena.set_camera(camera_name=name,pos=position.tolist(),quat=[q[3],*q[:3]],camera_attribs={"fovy":str(fovy)})
        # Policy camera "image": the left side view of the 30 cm plug-to-panel gap, which the arm does not block while
        # inserting.
        camera("panel_closeup",[-.1025,.50,1.30],[-.0725,0.,.97],60)
        camera("agentview",[-1.0,-.60,1.55],[-.20,0.,.96],55)
        camera("panel_oblique",[-.55,.40,1.22],[-.28,0.,.91],48)

    def _reset_internal(self) -> None:
        super()._reset_internal()
        if self._requested_episode is None:
            self.port_order = PORT_ORDERS[np.random.randint(len(PORT_ORDERS))]
            self.target_lane = int(np.random.randint(len(PORT_LANES)))
            self.cable_lane = int(np.random.randint(len(CABLE_LANES)))
        else:
            self.port_order, self.target_lane, self.cable_lane = self._requested_episode

        model = self.sim.model
        # Every visual geom named <panel>_port_<lane>_color_* (the cone mouth) takes the lane's layout color, and so
        # does the socket sleeve behind it (<panel>_port_<lane>_well_wall_*).
        prefixes = {lane: (f"{PANEL_NAME}_port_{lane}_color_", f"{PANEL_NAME}_port_{lane}_well_wall_")
                    for lane in range(len(PORT_LANES))}
        for index in range(model.ngeom):
            name = model.geom_id2name(index) or ""
            for lane, color in enumerate(self.port_order):
                if name.startswith(prefixes[lane]) and name.endswith("_visual"):
                    model.geom_rgba[index] = COLOR_RGBA[color]
        cable = self.get_object(PLUG_NAME)
        root_joint = cable.joints[-1]
        pose = self.sim.data.get_joint_qpos(root_joint).copy()
        self.sim.forward()  # Update fixture transforms after LIBERO placement, before reading table height.
        panel_body = model.body_name2id(self.get_object(PANEL_NAME).root_body)
        table_z = float(self.sim.data.body_xpos[panel_body][2])
        if getattr(self, "_start_pose", None) is not None:
            x, y, yaw = self._start_pose
            start_source = "given_pose"
        else:
            # Uniform by area in the start disk; drawn from the seeded LIBERO generator.
            radius = UPRIGHT_START_RADIUS_M * np.sqrt(np.random.uniform(0.0, 1.0))
            angle = np.random.uniform(0.0, 2.0 * np.pi)
            x = UPRIGHT_START_CENTER[0] + radius * np.cos(angle)
            y = UPRIGHT_START_CENTER[1] + radius * np.sin(angle)
            yaw = float(np.random.uniform(-UPRIGHT_MAX_YAW_RAD, UPRIGHT_MAX_YAW_RAD))
            start_source = "seeded_disk_sample"
        pose[:3] = (x, y, table_z + 0.045)
        pose[3:] = horizontal_connector_quaternion(yaw)
        self.sim.data.set_joint_qpos(root_joint, pose)
        self.sim.forward()
        self.initialization_record = {
            "profile": "suite3_upright", "connector_root_xyz": pose[:3].tolist(),
            "yaw_radians": float(yaw), "table_z": table_z, "start_source": start_source,
            "start_disk": {"center_xy_m": list(UPRIGHT_START_CENTER), "radius_m": UPRIGHT_START_RADIUS_M,
                           "max_yaw_rad": UPRIGHT_MAX_YAW_RAD},
            "panel_root_xyz": self.sim.data.body_xpos[panel_body].tolist(),
            "cradle_root_xyz": self.sim.data.body_xpos[model.body_name2id(self.get_object(CRADLE_NAME).root_body)].tolist(),
        }

    def insertion_lane(self) -> int | None:
        """Return the physically occupied socket, whether its color matches or not."""
        model, data = self.sim.model, self.sim.data
        tip_id = model.site_name2id(f"{PLUG_NAME}_insertion_tip")
        tip = data.site_xpos[tip_id]
        plug_axis = data.site_xmat[tip_id].reshape(3, 3)[:, 2]
        for lane in range(len(PORT_LANES)):
            entry_id = model.site_name2id(self.port_entry_site(lane))
            bottom_id = model.site_name2id(self.port_bottom_site(lane))
            entry, bottom = data.site_xpos[entry_id], data.site_xpos[bottom_id]
            socket_axis = data.site_xmat[entry_id].reshape(3, 3)[:, 2]
            well_depth = float(np.dot(entry - bottom, socket_axis))
            if is_inserted(
                tip,
                plug_axis,
                entry,
                socket_axis,
                minimum_depth=0.40 * well_depth,  # 8 mm of the 20 mm well
                maximum_depth=well_depth + 0.002,
                # Sockets have 3.5 mm radial play. A barrel pressed against the wall sits
                # slightly beyond the play (contact penetration), so the gate is play + 1 mm.
                maximum_lateral_error=0.0045,
                maximum_angle_degrees=25.0,
            ):
                return lane
        return None

    def is_plugged(self, plug_name: str, panel_name: str) -> bool:
        return bool(plug_name == PLUG_NAME and panel_name == PANEL_NAME and self.insertion_lane() == self.target_lane)

    def _check_success(self) -> bool:
        return bool(super()._check_success())
