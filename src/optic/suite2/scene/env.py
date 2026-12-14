"""Three colored cups and three receiving containers in a fixed LIBERO scene.

It builds on the one-cup base scene (optic.suite2.base) and its physical assets. Ceramic colors and wood materials are
assigned before model compilation. Only reset writes object poses; the robot moves the free-body cups through
contacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral
from pathlib import Path

from libero.libero.envs.bddl_base_domain import TASK_MAPPING, register_problem
from libero.libero.envs.regions import REGION_SAMPLERS
from libero.libero.envs.regions.workspace_region_sampler import TableRegionSampler
import numpy as np

from optic.suite2.scene.visual_style import BIN_COLORS, CUP_COLORS, style_manifest, style_object

from optic.suite2.base.env import (
    BIN_FLOOR_TOP,
    BIN_HEIGHT,
    BIN_INNER_HALF_WIDTH,
    CANDY_RADIUS,
    CONTAINMENT_TOLERANCE,
    CUP_HEIGHT,
    CUP_INNER_RADIUS,
    MIN_SUCCESSFUL_CANDIES,
)


BDDL_PATH = Path(__file__).resolve().parent / "scene.bddl"
SOURCE_SLOTS = ("A", "B", "C")
DESTINATION_SLOTS = ("M", "N", "O")
# The native Panda wrist sweeps beyond the side of the selected cup. A 300 mm
# source spacing clears the passive cups; shifting the row keeps C's hover
# inside the already reachable positive-Y workspace.
LAYOUTS = {
    "compact": {
        "sources": {"A": (-0.20, -0.38), "B": (-0.20, -0.08), "C": (-0.20, 0.22)},
        "destinations": {"M": (0.02, -0.22), "N": (0.02, 0.0), "O": (0.02, 0.22)},
    },
    "wide": {
        "sources": {"A": (-0.32, -0.38), "B": (-0.32, -0.08), "C": (-0.32, 0.22)},
        "destinations": {"M": (0.08, -0.28), "N": (0.08, -0.06), "O": (0.08, 0.16)},
    },
}
LAYOUTS["inward"] = {
    "sources": dict(LAYOUTS["wide"]["sources"]),
    "destinations": {slot: (0.04, y) for slot, (_, y) in LAYOUTS["wide"]["destinations"].items()},
}
LAYOUTS["closer"] = {
    "sources": dict(LAYOUTS["wide"]["sources"]),
    "destinations": {slot: (0.0, y) for slot, (_, y) in LAYOUTS["wide"]["destinations"].items()},
}
DEFAULT_LAYOUT = "closer"
MAX_XY_OFFSET_RADIUS_M = 0.005
XY_OFFSET_VALIDATION_TOLERANCE_M = 1e-9
CUP_STYLE_SLOT_BY_ID = {identity: slot for identity, slot in enumerate(SOURCE_SLOTS, start=1)}
BIN_STYLE_SLOT_BY_ID = {identity: slot for identity, slot in enumerate(DESTINATION_SLOTS, start=1)}
# BDDL's lexer lowercases every token; actual model object names must match it.
CUP_NAMES = {slot: f"candy_cup_{slot.lower()}" for slot in SOURCE_SLOTS}
BIN_NAMES = {slot: f"receiving_bin_{slot.lower()}" for slot in DESTINATION_SLOTS}
CANDY_GROUPS = {slot: tuple(f"candy_ball_{slot.lower()}_{i}" for i in range(1, 10)) for slot in SOURCE_SLOTS}
INVENTORY_COLUMNS = tuple(f"cup_{slot}" for slot in SOURCE_SLOTS) + tuple(
    f"bin_{slot}" for slot in DESTINATION_SLOTS
) + ("elsewhere",)

REGION_SAMPLERS["libero_pour_three_candy_tabletop"] = {"table": TableRegionSampler}


def _identity_mapping(values: Mapping[str, int] | None, slots: tuple[str, ...], label: str) -> dict[str, int]:
    """Require a complete permutation; identities are independent of slot names."""
    if values is None:
        return dict(zip(slots, range(1, len(slots) + 1), strict=True))
    if not isinstance(values, Mapping) or set(values) != set(slots):
        raise ValueError(f"{label} must map exactly {slots} to identities 1, 2, 3")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) for value in values.values()):
        raise ValueError(f"{label} identities must be integers 1, 2, 3")
    result = {slot: int(values[slot]) for slot in slots}
    if set(result.values()) != set(range(1, len(slots) + 1)):
        raise ValueError(f"{label} must contain each identity 1, 2, 3 exactly once")
    return result


def _xy_offsets(
    values: Mapping[str, Sequence[float]] | None, slots: tuple[str, ...], label: str
) -> dict[str, tuple[float, float]]:
    """Normalize partial offsets, bounding each object's radial displacement."""
    if values is None:
        values = {}
    if not isinstance(values, Mapping) or not set(values).issubset(slots):
        raise ValueError(f"{label} keys must be a subset of {slots}")
    result = {}
    for slot in slots:
        try:
            offset = np.asarray(values.get(slot, (0.0, 0.0)))
            if offset.shape != (2,) or offset.dtype.kind not in "iuf":
                raise ValueError("Expected two real numeric values")
            offset = offset.astype(np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{label}[{slot!r}] must contain two real numeric values") from error
        if not np.isfinite(offset).all():
            raise ValueError(f"{label}[{slot!r}] must be finite")
        if np.linalg.norm(offset) > MAX_XY_OFFSET_RADIUS_M + XY_OFFSET_VALIDATION_TOLERANCE_M:
            raise ValueError(f"{label}[{slot!r}] exceeds the 5 mm radial displacement limit")
        result[slot] = (float(offset[0]), float(offset[1]))
    return result


def _actual_coordinates(
    layout: str,
    source_xy_offsets: Mapping[str, Sequence[float]] | None = None,
    destination_xy_offsets: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, dict[str, tuple[float, float]]]:
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {tuple(LAYOUTS)}, got {layout!r}")
    source_offsets = _xy_offsets(source_xy_offsets, SOURCE_SLOTS, "source_xy_offsets")
    destination_offsets = _xy_offsets(destination_xy_offsets, DESTINATION_SLOTS, "destination_xy_offsets")
    return {
        "source_xy_offsets": source_offsets,
        "destination_xy_offsets": destination_offsets,
        "sources": {
            slot: tuple(
                center + delta
                for center, delta in zip(LAYOUTS[layout]["sources"][slot], source_offsets[slot], strict=True)
            )
            for slot in SOURCE_SLOTS
        },
        "destinations": {
            slot: tuple(
                center + delta
                for center, delta in zip(LAYOUTS[layout]["destinations"][slot], destination_offsets[slot], strict=True)
            )
            for slot in DESTINATION_SLOTS
        },
    }


def layout_manifest(
    layout: str = DEFAULT_LAYOUT,
    *,
    cup_identity_by_slot: Mapping[str, int] | None = None,
    bin_identity_by_slot: Mapping[str, int] | None = None,
    source_xy_offsets: Mapping[str, Sequence[float]] | None = None,
    destination_xy_offsets: Mapping[str, Sequence[float]] | None = None,
) -> dict:
    """Describe identities and the actual reset coordinates for one scene."""
    cup_identities = _identity_mapping(cup_identity_by_slot, SOURCE_SLOTS, "cup_identity_by_slot")
    bin_identities = _identity_mapping(bin_identity_by_slot, DESTINATION_SLOTS, "bin_identity_by_slot")
    coordinates = _actual_coordinates(layout, source_xy_offsets, destination_xy_offsets)
    sources, destinations = coordinates["sources"], coordinates["destinations"]
    distances = {
        f"{source}_to_{destination}": math.dist(source_xy, destination_xy)
        for source, source_xy in sources.items()
        for destination, destination_xy in destinations.items()
    }
    return {
        "layout": layout,
        "appearance": style_manifest(),
        "cup_identity_by_slot": cup_identities,
        "bin_identity_by_slot": bin_identities,
        "source_xy_offsets": {slot: list(offset) for slot, offset in coordinates["source_xy_offsets"].items()},
        "destination_xy_offsets": {
            slot: list(offset) for slot, offset in coordinates["destination_xy_offsets"].items()
        },
        "max_xy_offset_radius_m": MAX_XY_OFFSET_RADIUS_M,
        "row_separation_m": abs(LAYOUTS[layout]["sources"]["A"][0] - LAYOUTS[layout]["destinations"]["M"][0]),
        "row_separation_scope": "nominal slot-center rows; individual coordinates may have bounded offsets",
        "source_A_destination_M_x_separation_m": abs(sources["A"][0] - destinations["M"][0]),
        "source_destination_distances_m": distances,
        "sources": {
            slot: {
                "object_name": CUP_NAMES[slot],
                "identity": cup_identities[slot],
                "appearance_slot": CUP_STYLE_SLOT_BY_ID[cup_identities[slot]],
                "nominal_xy_m": list(LAYOUTS[layout]["sources"][slot]),
                "xy_offset_m": list(coordinates["source_xy_offsets"][slot]),
                "xy_m": list(sources[slot]),
                "color": CUP_COLORS[CUP_STYLE_SLOT_BY_ID[cup_identities[slot]]]["name"],
                "rgba": list(CUP_COLORS[CUP_STYLE_SLOT_BY_ID[cup_identities[slot]]]["rgba"]),
                "candies": list(CANDY_GROUPS[slot]),
            }
            for slot in SOURCE_SLOTS
        },
        "destinations": {
            slot: {
                "object_name": BIN_NAMES[slot],
                "identity": bin_identities[slot],
                "appearance_slot": BIN_STYLE_SLOT_BY_ID[bin_identities[slot]],
                "nominal_xy_m": list(LAYOUTS[layout]["destinations"][slot]),
                "xy_offset_m": list(coordinates["destination_xy_offsets"][slot]),
                "xy_m": list(destinations[slot]),
                "color": BIN_COLORS[BIN_STYLE_SLOT_BY_ID[bin_identities[slot]]]["name"],
                "rgba": list(BIN_COLORS[BIN_STYLE_SLOT_BY_ID[bin_identities[slot]]]["rgba"]),
                "shape": "square receiving bin",
            }
            for slot in DESTINATION_SLOTS
        },
        "candies_per_cup": 9,
        "total_candies": 27,
    }


def bddl_for_route(
    source: str,
    destination: str,
    layout: str = DEFAULT_LAYOUT,
    *,
    source_xy_offsets: Mapping[str, Sequence[float]] | None = None,
    destination_xy_offsets: Mapping[str, Sequence[float]] | None = None,
) -> str:
    """Generate matching initial regions and goal for the chosen layout."""
    if source not in SOURCE_SLOTS or destination not in DESTINATION_SLOTS:
        raise ValueError("Unknown source or destination")
    coordinates = _actual_coordinates(layout, source_xy_offsets, destination_xy_offsets)
    # Preserve historical zero-offset formatting, but do not quantize collection
    # offsets to millimeters. Reset uses the same computed coordinates below.
    has_offsets = any(
        any(offset)
        for role in ("source_xy_offsets", "destination_xy_offsets")
        for offset in coordinates[role].values()
    )
    precision = 9 if has_offsets else 3
    template = BDDL_PATH.read_text()
    for prefix, role in (("cup", "sources"), ("bin", "destinations")):
        for slot, (x, y) in coordinates[role].items():
            marker = f"({prefix}_{slot}_start "
            lines = template.splitlines()
            matches = [index for index, line in enumerate(lines) if line.lstrip().startswith(marker)]
            if len(matches) != 1:
                raise RuntimeError(f"Missing or ambiguous region: {marker}")
            lines[matches[0]] = (
                f"    ({prefix}_{slot}_start (:target main_table) "
                f"(:ranges (({x - 0.001:.{precision}f} {y - 0.001:.{precision}f} "
                f"{x + 0.001:.{precision}f} {y + 0.001:.{precision}f}))) "
                "(:yaw_rotation ((0.0 0.0))))"
            )
            template = "\n".join(lines) + "\n"
    goal_marker = "  (:goal (And (In candy_ball_A_1 receiving_bin_M_contain_region)))"
    goal = f"  (:goal (And (In {CANDY_GROUPS[source][0]} {BIN_NAMES[destination]}_contain_region)))"
    if template.count(goal_marker) != 1:
        raise RuntimeError("Scene BDDL route marker is missing or ambiguous")
    return template.replace(goal_marker, goal)


@register_problem
class Libero_Pour_Three_Candy_Tabletop(TASK_MAPPING["libero_pour_candy_tabletop"]):  # noqa: N801
    """Transfer the selected cup's candies into the selected receiving bin."""

    def __init__(
        self,
        bddl_file_name: str,
        *args,
        source_slot: str = "A",
        destination_slot: str = "M",
        layout: str = DEFAULT_LAYOUT,
        cup_identity_by_slot: Mapping[str, int] | None = None,
        bin_identity_by_slot: Mapping[str, int] | None = None,
        source_xy_offsets: Mapping[str, Sequence[float]] | None = None,
        destination_xy_offsets: Mapping[str, Sequence[float]] | None = None,
        **kwargs,
    ) -> None:
        if source_slot not in SOURCE_SLOTS:
            raise ValueError(f"source_slot must be one of {SOURCE_SLOTS}, got {source_slot!r}")
        if destination_slot not in DESTINATION_SLOTS:
            raise ValueError(f"destination_slot must be one of {DESTINATION_SLOTS}, got {destination_slot!r}")
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {tuple(LAYOUTS)}, got {layout!r}")
        self.cup_identity_by_slot = _identity_mapping(cup_identity_by_slot, SOURCE_SLOTS, "cup_identity_by_slot")
        self.bin_identity_by_slot = _identity_mapping(bin_identity_by_slot, DESTINATION_SLOTS, "bin_identity_by_slot")
        coordinates = _actual_coordinates(layout, source_xy_offsets, destination_xy_offsets)
        self.layout = layout
        self.source_xy_offsets = coordinates["source_xy_offsets"]
        self.destination_xy_offsets = coordinates["destination_xy_offsets"]
        self.source_xy = coordinates["sources"]
        self.destination_xy = coordinates["destinations"]
        self.source_slot = source_slot
        self.destination_slot = destination_slot
        self.selected_cup_name = CUP_NAMES[source_slot]
        self.selected_bin_name = BIN_NAMES[destination_slot]
        self.selected_candy_names = CANDY_GROUPS[source_slot]
        super().__init__(bddl_file_name, *args, **kwargs)

    def _load_objects_in_arena(self, mujoco_arena) -> None:
        super()._load_objects_in_arena(mujoco_arena)
        for slot, name in CUP_NAMES.items():
            style_slot = CUP_STYLE_SLOT_BY_ID[self.cup_identity_by_slot[slot]]
            style_object(self.objects_dict[name], "cup", style_slot)

    def _load_fixtures_in_arena(self, mujoco_arena) -> None:
        super()._load_fixtures_in_arena(mujoco_arena)
        for slot, name in BIN_NAMES.items():
            style_slot = BIN_STYLE_SLOT_BY_ID[self.bin_identity_by_slot[slot]]
            style_object(self.fixtures_dict[name], "receiver", style_slot)

    def _setup_camera(self, mujoco_arena) -> None:
        super()._setup_camera(mujoco_arena)
        # Retain LIBERO agentview pose; 52 degrees keeps outer M pouring in view.
        agentview = mujoco_arena.worldbody.find("./camera[@name='agentview']")
        if agentview is None:
            raise ValueError("LIBERO arena is missing its native agentview camera")
        agentview.set("fovy", "52")
        mujoco_arena.set_camera(
            camera_name="scene_overview",
            pos=[0.72, 0.0, 1.72],
            quat=[0.638018, 0.304850, 0.304850, 0.638018],
            camera_attribs={"fovy": "65"},
        )

    def _reset_internal(self) -> None:
        # Bypass the one-cup reset, whose names do not exist in this scene.
        # Preserve the tabletop/robot sampler reset before assigning all slots.
        TASK_MAPPING["libero_tabletop_manipulation"]._reset_internal(self)
        if self.deterministic_reset:
            return
        table_z = float(self.table_offset[2])
        for slot, name in BIN_NAMES.items():
            body_id = self.sim.model.body_name2id(self.get_object(name).root_body)
            self.sim.model.body_pos[body_id] = [*self.destination_xy[slot], table_z]
            self.sim.model.body_quat[body_id] = [1.0, 0.0, 0.0, 0.0]
        for slot, cup_name in CUP_NAMES.items():
            cup_base = np.array([*self.source_xy[slot], table_z], dtype=np.float64)
            self._set_free_body(cup_name, cup_base)
            for index, candy_name in enumerate(CANDY_GROUPS[slot]):
                layer, within_layer = divmod(index, 3)
                angle = 2.0 * math.pi * within_layer / 3.0 + layer * math.pi / 3.0
                local = np.array(
                    [0.010 * math.cos(angle), 0.010 * math.sin(angle), 0.011 + 0.0137 * layer],
                    dtype=np.float64,
                )
                self._set_free_body(candy_name, cup_base + local)
        self.sim.forward()

    def cup_position(self) -> np.ndarray:
        return self.body_position(self.selected_cup_name)

    def bin_position(self) -> np.ndarray:
        return self.body_position(self.selected_bin_name)

    def cup_grasp_position(self) -> np.ndarray:
        rotation = self._body_rotation(self.selected_cup_name)
        return self.cup_position() + rotation @ np.array([0.0, 0.0, 0.055])

    def _body_rotation(self, name: str) -> np.ndarray:
        body_id = self.sim.model.body_name2id(self.get_object(name).root_body)
        return np.asarray(self.sim.data.body_xmat[body_id]).reshape(3, 3)

    def _inside_cup(self, world_position: np.ndarray, cup_name: str | None = None) -> bool:
        name = self.selected_cup_name if cup_name is None else cup_name
        local = self._body_rotation(name).T @ (world_position - self.body_position(name))
        return bool(
            np.linalg.norm(local[:2]) <= CUP_INNER_RADIUS - CANDY_RADIUS + CONTAINMENT_TOLERANCE
            and 0.004 + CANDY_RADIUS - CONTAINMENT_TOLERANCE
            <= local[2]
            <= CUP_HEIGHT - CANDY_RADIUS + CONTAINMENT_TOLERANCE
        )

    def _inside_bin(self, world_position: np.ndarray, bin_name: str | None = None) -> bool:
        name = self.selected_bin_name if bin_name is None else bin_name
        local = self._body_rotation(name).T @ (world_position - self.body_position(name))
        return bool(
            abs(local[0]) <= BIN_INNER_HALF_WIDTH - CANDY_RADIUS + CONTAINMENT_TOLERANCE
            and abs(local[1]) <= BIN_INNER_HALF_WIDTH - CANDY_RADIUS + CONTAINMENT_TOLERANCE
            and BIN_FLOOR_TOP + CANDY_RADIUS - CONTAINMENT_TOLERANCE
            <= local[2]
            <= BIN_HEIGHT - CANDY_RADIUS + CONTAINMENT_TOLERANCE
        )

    def counts(self) -> dict[str, int]:
        """Selected cup's nine candies in selected cup/bin or anywhere else."""
        row = self.inventory()[self.source_slot]
        in_cup = row[f"cup_{self.source_slot}"]
        in_bin = row[f"bin_{self.destination_slot}"]
        return {"in_cup": in_cup, "in_bin": in_bin, "elsewhere": 9 - in_cup - in_bin}

    def inventory(self) -> dict[str, dict[str, int]]:
        """Rows are original candy groups; columns are every cup/bin/elsewhere.

        The labels are ``cup_A`` / ``cup_B`` / ``cup_C``, ``bin_M`` /
        ``bin_N`` / ``bin_O``, and ``elsewhere``. Each row sums to nine.
        """
        result = {}
        for group, candy_names in CANDY_GROUPS.items():
            row = {**{f"cup_{s}": 0 for s in SOURCE_SLOTS}, **{f"bin_{s}": 0 for s in DESTINATION_SLOTS}}
            row["elsewhere"] = 0
            for name in candy_names:
                position = self.body_position(name)
                location = "elsewhere"
                # Cups first: a cup lowered into a bin overlaps the bin's volume, and its candies have not been poured.
                for slot, cup_name in CUP_NAMES.items():
                    if self._inside_cup(position, cup_name):
                        location = f"cup_{slot}"
                        break
                if location == "elsewhere":
                    for slot, bin_name in BIN_NAMES.items():
                        if self._inside_bin(position, bin_name):
                            location = f"bin_{slot}"
                            break
                row[location] += 1
            result[group] = row
        return result

    def cup_upright(self, maximum_angle_degrees: float = 8.0, cup_name: str | None = None) -> bool:
        name = self.selected_cup_name if cup_name is None else cup_name
        return bool(self._body_rotation(name)[2, 2] >= math.cos(math.radians(maximum_angle_degrees)))

    def initial_state_ok(self) -> bool:
        inventory = self.inventory()
        return all(
            self.cup_upright(cup_name=CUP_NAMES[slot]) and inventory[slot][f"cup_{slot}"] == 9
            for slot in SOURCE_SLOTS
        )

    def _check_success(self) -> bool:
        inventory = self.inventory()
        if inventory[self.source_slot][f"bin_{self.destination_slot}"] < MIN_SUCCESSFUL_CANDIES:
            return False
        return all(
            inventory[slot][f"cup_{slot}"] == 9 and self.cup_upright(cup_name=CUP_NAMES[slot])
            for slot in SOURCE_SLOTS
            if slot != self.source_slot
        )
