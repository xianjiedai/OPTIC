"""Insertion geometry for the color cable task."""

from __future__ import annotations

import math

import numpy as np


def is_inserted(
    plug_tip: np.ndarray,
    plug_outward_axis: np.ndarray,
    socket_entry: np.ndarray,
    socket_outward_axis: np.ndarray,
    *,
    minimum_depth: float,
    maximum_depth: float,
    maximum_lateral_error: float = 0.001,
    maximum_angle_degrees: float = 5.0,
) -> bool:
    """Check that a round plug is inside a socket, not merely over its rim."""
    tip = np.asarray(plug_tip, dtype=float)
    entry = np.asarray(socket_entry, dtype=float)
    plug_axis = np.asarray(plug_outward_axis, dtype=float)
    socket_axis = np.asarray(socket_outward_axis, dtype=float)
    if any(value.shape != (3,) for value in (tip, entry, plug_axis, socket_axis)):
        raise ValueError("positions and axes must be three-dimensional vectors")
    if not 0 < minimum_depth < maximum_depth:
        raise ValueError("expected 0 < minimum_depth < maximum_depth")
    if maximum_lateral_error <= 0 or not 0 < maximum_angle_degrees < 90:
        raise ValueError("alignment tolerances must be positive")
    plug_norm = np.linalg.norm(plug_axis)
    socket_norm = np.linalg.norm(socket_axis)
    if plug_norm < 1e-9 or socket_norm < 1e-9:
        return False
    plug_axis = plug_axis / plug_norm
    socket_axis = socket_axis / socket_norm
    depth = -float(np.dot(tip - entry, socket_axis))
    lateral_error = np.linalg.norm(tip - entry + depth * socket_axis)
    return bool(
        minimum_depth <= depth <= maximum_depth
        and lateral_error <= maximum_lateral_error
        and np.dot(plug_axis, socket_axis) >= math.cos(math.radians(maximum_angle_degrees))
    )
