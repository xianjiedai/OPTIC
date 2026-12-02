"""Initial connector-root sampling regions for Task Suite 3.

The disks are sampling definitions only; no circle or region ID is rendered.
All coordinates refer to the connector's MuJoCo root, not the gripper site.
"""

from __future__ import annotations

import math
from typing import Any

START_PROFILE_ID = "suite3_three_circles"
CIRCLE_CENTERS = ((-0.380, -0.200), (-0.380, -0.170), (-0.380, -0.140))
CIRCLE_RADIUS_M = 0.010
MAX_YAW_RAD = math.radians(5.0)
START_REGION_MANIFEST = {
    "profile": START_PROFILE_ID,
    "reference_point": "connector MuJoCo root before the first action",
    "coordinate_frame": "MuJoCo world XY, metres",
    "circle_centers_xy_m": [list(center) for center in CIRCLE_CENTERS],
    "circle_radius_m": CIRCLE_RADIUS_M,
    "adjacent_center_spacing_m": 0.030,
    "yaw_range_radians": [-MAX_YAW_RAD, MAX_YAW_RAD],
    "sampling": "uniform area: radius=R*sqrt(U), angle=2*pi*V",
    "circle_selection": "balanced 40 groups per circle and layout; shuffled within each repetition",
    "goal_resets": "same circle, position, orientation and seed for all three target ports",
    "region_markers_rendered": False,
}


def sample_start(region_id: int, rng: Any) -> tuple[float, float, float]:
    if region_id not in range(len(CIRCLE_CENTERS)):
        raise ValueError(f"Invalid starting circle: {region_id}")
    radius = CIRCLE_RADIUS_M * math.sqrt(float(rng.uniform(0.0, 1.0)))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    center_x, center_y = CIRCLE_CENTERS[region_id]
    return (center_x + radius * math.cos(angle), center_y + radius * math.sin(angle),
            float(rng.uniform(-MAX_YAW_RAD, MAX_YAW_RAD)))


def validate_start(region_id: int, pose: tuple[float, float, float]) -> None:
    if region_id not in range(len(CIRCLE_CENTERS)) or len(pose) != 3:
        raise ValueError("Invalid circle or initialization pose")
    if not all(math.isfinite(value) for value in pose):
        raise ValueError("Initialization pose must be finite")
    cx, cy = CIRCLE_CENTERS[region_id]
    if math.hypot(pose[0] - cx, pose[1] - cy) > CIRCLE_RADIUS_M + 1e-10:
        raise ValueError("Initialization pose lies outside its circle")
    if abs(pose[2]) > MAX_YAW_RAD + 1e-10:
        raise ValueError("Initialization yaw lies outside the allowed range")


def horizontal_connector_quaternion(yaw: float) -> tuple[float, float, float, float]:
    pitch = -math.pi / 2
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return cy * cp, -sy * sp, cy * sp, sy * cp
