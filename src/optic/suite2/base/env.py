"""One-cup LIBERO candy-pouring base scene with physical free-body pellets.

Importing this module registers the BDDL task and its three local MJCF assets.
Only ``_reset_internal`` writes object poses. Rollouts use ordinary Panda control,
contacts, and gravity; no equality welds or mocap bodies are involved.
"""

from __future__ import annotations

import math
from pathlib import Path
import re

from libero.libero.envs.base_object import register_object
from libero.libero.envs.bddl_base_domain import TASK_MAPPING, register_problem
import libero.libero.envs.problems.libero_tabletop_manipulation  # noqa: F401
from libero.libero.envs.regions import REGION_SAMPLERS
from libero.libero.envs.regions.workspace_region_sampler import TableRegionSampler
import numpy as np
from robosuite.models.objects import MujocoXMLObject


ASSET_DIR = Path(__file__).resolve().parent / "assets"
BDDL_PATH = Path(__file__).resolve().parent / "pour_candy.bddl"

CUP_NAME = "candy_cup_1"
BIN_NAME = "receiving_bin_1"
CANDY_NAMES = tuple(f"candy_ball_{i}" for i in range(1, 10))

SOURCE_XY = (-0.12, -0.18)
TARGET_XY = (0.08, 0.18)
CUP_HEIGHT = 0.070
CUP_INNER_RADIUS = 0.0225
BIN_HEIGHT = 0.055
BIN_FLOOR_TOP = 0.012
BIN_INNER_HALF_WIDTH = 0.085
CANDY_RADIUS = 0.0065
MIN_SUCCESSFUL_CANDIES = 8
CONTAINMENT_TOLERANCE = 0.001

REGION_SAMPLERS["libero_pour_candy_tabletop"] = {"table": TableRegionSampler}


class _PourAsset(MujocoXMLObject):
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
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class CandyCup(_PourAsset):
    asset_filename = "candy_cup.xml"

    def __init__(self, name: str) -> None:
        super().__init__(name, joints=[{"type": "free", "damping": "0.001"}])


@register_object
class ReceivingBin(_PourAsset):
    asset_filename = "receiving_bin.xml"

    def __init__(self, name: str, joints: None = None) -> None:
        super().__init__(name, joints=joints)


@register_object
class CandyBall(_PourAsset):
    asset_filename = "candy_ball.xml"

    def __init__(self, name: str) -> None:
        super().__init__(name, joints=[{"type": "free", "damping": "0.00000001"}])


@register_problem
class Libero_Pour_Candy_Tabletop(TASK_MAPPING["libero_tabletop_manipulation"]):  # noqa: N801
    """Panda transfers at least eight of nine balls by tilting a grasped cup."""

    def __init__(self, bddl_file_name: str, *args, **kwargs) -> None:
        if kwargs.get("use_object_obs", False):
            raise ValueError("The pouring scene requires use_object_obs=False to avoid state-label leakage")
        kwargs["use_object_obs"] = False
        super().__init__(bddl_file_name, *args, **kwargs)

    def _load_model(self) -> None:
        super()._load_model()
        # Small balls need a finer integration step. Match the substep schedule
        # to that physical timestep; the controller rate stays as configured.
        self.model.root.find("option").set("timestep", "0.001")

    def initialize_time(self, control_freq: int) -> None:
        super().initialize_time(control_freq)
        self.model_timestep = float(self.sim.model.opt.timestep)

    def _setup_observables(self):
        # Vendored LIBERO assumes object observables exist while building them.
        # Remove the entire object modality after that construction completes.
        requested = self.use_object_obs
        self.use_object_obs = True
        try:
            observables = super()._setup_observables()
        finally:
            self.use_object_obs = requested
        if not requested:
            for name in [name for name, value in observables.items() if value.modality == "object"]:
                del observables[name]
        return observables

    def _load_fixtures_in_arena(self, mujoco_arena) -> None:
        self.z_offset = 0.0
        super()._load_fixtures_in_arena(mujoco_arena)

    def _setup_camera(self, mujoco_arena) -> None:
        super()._setup_camera(mujoco_arena)
        mujoco_arena.set_camera(
            camera_name="pour_closeup",
            pos=[0.53, 0.0, 1.42],
            quat=[0.638018, 0.304850, 0.304850, 0.638018],
            camera_attribs={"fovy": "60"},
        )

    def _set_free_body(self, name: str, xyz: np.ndarray) -> None:
        obj = self.get_object(name)
        joint = obj.joints[-1]
        self.sim.data.set_joint_qpos(joint, np.concatenate([xyz, [1.0, 0.0, 0.0, 0.0]]))
        joint_id = self.sim.model.joint_name2id(joint)
        dof_start = self.sim.model.jnt_dofadr[joint_id]
        self.sim.data.qvel[dof_start : dof_start + 6] = 0.0

    def _reset_internal(self) -> None:
        super()._reset_internal()
        if self.deterministic_reset:
            return

        # LIBERO's tabletop table_offset is the actual top surface height.
        # The cup and bin assets have their origin at the underside of the base.
        table_z = float(self.table_offset[2])
        self.sim.model.body_pos[self.sim.model.body_name2id(self.get_object(BIN_NAME).root_body)] = [
            TARGET_XY[0],
            TARGET_XY[1],
            table_z,
        ]
        cup_base = np.array([*SOURCE_XY, table_z], dtype=np.float64)
        self._set_free_body(CUP_NAME, cup_base)

        # A 55 mm outer-diameter cup cannot hold a 3 x 3 single layer of
        # 13 mm balls. Use three triangular layers of three non-overlapping
        # balls, keeping all nine inside the physical cavity at reset.
        for index, name in enumerate(CANDY_NAMES):
            layer, within_layer = divmod(index, 3)
            angle = 2.0 * math.pi * within_layer / 3.0 + layer * math.pi / 3.0
            radius = 0.010
            local = np.array(
                [radius * math.cos(angle), radius * math.sin(angle), 0.011 + 0.0137 * layer],
                dtype=np.float64,
            )
            self._set_free_body(name, cup_base + local)
        self.sim.forward()

    def body_position(self, name: str) -> np.ndarray:
        body_id = self.sim.model.body_name2id(self.get_object(name).root_body)
        return np.asarray(self.sim.data.body_xpos[body_id], dtype=np.float64).copy()

    def cup_position(self) -> np.ndarray:
        return self.body_position(CUP_NAME)

    def bin_position(self) -> np.ndarray:
        return self.body_position(BIN_NAME)

    def cup_grasp_position(self) -> np.ndarray:
        """Nominal grasp, 55 mm above the bottom so the palm clears the rim."""
        cup_id = self.sim.model.body_name2id(self.get_object(CUP_NAME).root_body)
        rotation = np.asarray(self.sim.data.body_xmat[cup_id]).reshape(3, 3)
        return self.cup_position() + rotation @ np.array([0.0, 0.0, 0.055])

    def _inside_cup(self, world_position: np.ndarray) -> bool:
        cup_id = self.sim.model.body_name2id(self.get_object(CUP_NAME).root_body)
        rotation = np.asarray(self.sim.data.body_xmat[cup_id]).reshape(3, 3)
        local = rotation.T @ (world_position - self.cup_position())
        return bool(
            np.linalg.norm(local[:2]) <= CUP_INNER_RADIUS - CANDY_RADIUS + CONTAINMENT_TOLERANCE
            and 0.004 + CANDY_RADIUS - CONTAINMENT_TOLERANCE
            <= local[2]
            <= CUP_HEIGHT - CANDY_RADIUS + CONTAINMENT_TOLERANCE
        )

    def _inside_bin(self, world_position: np.ndarray) -> bool:
        bin_id = self.sim.model.body_name2id(self.get_object(BIN_NAME).root_body)
        rotation = np.asarray(self.sim.data.body_xmat[bin_id]).reshape(3, 3)
        local = rotation.T @ (world_position - self.bin_position())
        return bool(
            abs(local[0]) <= BIN_INNER_HALF_WIDTH - CANDY_RADIUS + CONTAINMENT_TOLERANCE
            and abs(local[1]) <= BIN_INNER_HALF_WIDTH - CANDY_RADIUS + CONTAINMENT_TOLERANCE
            and BIN_FLOOR_TOP + CANDY_RADIUS - CONTAINMENT_TOLERANCE
            <= local[2]
            <= BIN_HEIGHT - CANDY_RADIUS + CONTAINMENT_TOLERANCE
        )

    def counts(self) -> dict[str, int]:
        """Count balls in interior volumes with 1 mm soft-contact tolerance."""
        in_cup = in_bin = 0
        for name in CANDY_NAMES:
            pos = self.body_position(name)
            if self._inside_bin(pos):
                in_bin += 1
            elif self._inside_cup(pos):
                in_cup += 1
        return {"in_cup": in_cup, "in_bin": in_bin, "elsewhere": len(CANDY_NAMES) - in_cup - in_bin}

    def cup_upright(self, maximum_angle_degrees: float = 8.0) -> bool:
        cup_id = self.sim.model.body_name2id(self.get_object(CUP_NAME).root_body)
        axis = np.asarray(self.sim.data.body_xmat[cup_id]).reshape(3, 3)[:, 2]
        return bool(axis[2] >= math.cos(math.radians(maximum_angle_degrees)))

    def initial_state_ok(self) -> bool:
        tally = self.counts()
        return self.cup_upright() and tally["in_cup"] == len(CANDY_NAMES) and tally["in_bin"] == 0

    def _check_success(self) -> bool:
        return self.counts()["in_bin"] >= MIN_SUCCESSFUL_CANDIES
