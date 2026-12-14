"""Build the self-contained MJCF assets for the neutral-plug cable task.

The cord is a damped articulated chain. All three DC receptacles have the
same collision geometry; only their non-colliding colored rims change color.
The plug and every cable segment have a fixed, neutral appearance for all
target goals. make_cable() reproduces assets/dc_color_cable.xml.
"""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET


ASSET_DIR = Path(__file__).resolve().parent / "assets"
PORT_LANES = (-0.055, 0.0, 0.055)
CABLE_SEGMENTS = 9
SEGMENT_LENGTH = 0.023
RIM_SEGMENTS = 24
WELL_SEGMENTS = 20


def _add(parent: ET.Element, tag: str, **attrs: str) -> ET.Element:
    return ET.SubElement(parent, tag, {key.rstrip("_"): str(value) for key, value in attrs.items()})


def _geom_pair(parent: ET.Element, name: str, *, color: str, mass: str | None = None, **shape: str) -> None:
    collision = dict(shape, name=f"{name}_collision", group="0", contype="1", conaffinity="1", rgba="0 0 0 0")
    if mass is not None:
        collision["mass"] = mass
    _add(parent, "geom", **collision)
    _add(
        parent,
        "geom",
        **dict(shape, name=f"{name}_visual", group="1", contype="0", conaffinity="0", rgba=color, mass="0"),
    )


def _site(parent: ET.Element, name: str, pos: str) -> None:
    _add(parent, "site", name=name, pos=pos, size="0.001", rgba="0 0 0 0")


def _object(name: str) -> tuple[ET.Element, ET.Element, ET.Element]:
    root = ET.Element("mujoco", {"model": name})
    outer = _add(_add(root, "worldbody"), "body")
    return root, outer, _add(outer, "body", name="object")


def make_cable() -> ET.Element:
    root, outer, plug = _object("dc_color_cable")
    _geom_pair(
        plug,
        "grip",
        type="cylinder",
        pos="0 0 0.030",
        size="0.015 0.030",
        color="0.15 0.17 0.19 1",
        mass="0.048",
    )
    _geom_pair(
        plug,
        "barrel",
        type="cylinder",
        pos="0 0 -0.013",
        size="0.0075 0.013",
        color="0.72 0.75 0.78 1",
        mass="0.006",
    )
    _geom_pair(
        plug,
        "collar",
        type="cylinder",
        pos="0 0 0.001",
        size="0.012 0.002",
        color="0.63 0.66 0.69 1",
    )
    _geom_pair(
        plug,
        "strain_relief",
        type="capsule",
        fromto="0 0 0.058 0 0 0.070",
        size="0.007",
        color="0.16 0.17 0.18 1",
        mass="0.004",
    )
    _site(plug, "insertion_tip", "0 0 -0.026")
    parent = plug
    for index in range(CABLE_SEGMENTS):
        segment = _add(
            parent,
            "body",
            name=f"cable_segment_{index:02d}",
            pos=f"0 0 {0.068 if index == 0 else SEGMENT_LENGTH}",
        )
        _add(
            segment,
            "joint",
            name=f"cable_bend_{index:02d}",
            type="ball",
            damping="0.0001",
            stiffness="0.0006",
        )
        _geom_pair(
            segment,
            f"cable_{index:02d}",
            type="capsule",
            fromto=f"0 0 0 0 0 {SEGMENT_LENGTH}",
            size="0.0035",
            color="0.09 0.10 0.11 1",
            mass="0.001",
        )
        parent = segment
    _site(outer, "bottom_site", "0 0 -0.026")
    _site(outer, "top_site", "0 0 0.08")
    _site(outer, "horizontal_radius_site", "0.035 0 0.02")
    return root


def _face_piece(port: ET.Element, name: str, *, pos: str, size: str) -> None:
    _geom_pair(port, name, type="box", pos=pos, size=size, color="0.19 0.23 0.27 1")


def _receptacle(port: ET.Element, index: int) -> None:
    # A rectangular tile surrounds a real circular opening. There is no
    # convex mesh over the cavity; the 20 small collision walls form the rim.
    aperture_half = 0.013
    tile_half = 0.0275
    channel_half = 0.026
    bridge = tile_half - aperture_half
    side = channel_half - aperture_half
    for label, sign in (("front", -1), ("back", 1)):
        _face_piece(
            port,
            f"port_{index}_bridge_{label}",
            pos=f"0 {sign * (aperture_half + bridge / 2):.5f} 0.039",
            size=f"{channel_half} {bridge / 2:.5f} 0.019",
        )
    for label, sign in (("left", -1), ("right", 1)):
        _face_piece(
            port,
            f"port_{index}_side_{label}",
            pos=f"{sign * (aperture_half + side / 2):.5f} 0 0.039",
            size=f"{side / 2:.5f} {aperture_half} 0.019",
        )
    _geom_pair(
        port,
        f"port_{index}_floor",
        type="box",
        pos="0 0 0.021",
        size="0.026 0.025 0.001",
        color="0.06 0.08 0.10 1",
    )
    for wall_index in range(WELL_SEGMENTS):
        angle = wall_index * 2 * math.pi / WELL_SEGMENTS
        # Give the 7.5 mm radius barrel about 2.6 mm of radial clearance, so that small, normal grasp and
        # controller errors do not stall the insertion at the rim.
        x, y = 0.0123 * math.cos(angle), 0.0123 * math.sin(angle)
        _geom_pair(
            port,
            f"port_{index}_well_wall_{wall_index:02d}",
            type="box",
            pos=f"{x:.6f} {y:.6f} 0.039",
            size="0.0022 0.0020 0.019",
            quat=f"{math.cos(angle / 2):.6f} 0 0 {math.sin(angle / 2):.6f}",
            color="0.63 0.66 0.68 1",
        )
    # Colored ring appears on the top face and cannot obstruct insertion.
    for rim_index in range(RIM_SEGMENTS):
        a0 = rim_index * 2 * math.pi / RIM_SEGMENTS
        a1 = (rim_index + 1) * 2 * math.pi / RIM_SEGMENTS
        radius = 0.018
        _add(
            port,
            "geom",
            name=f"port_{index}_color_rim_{rim_index:02d}_visual",
            type="capsule",
            fromto=f"{radius * math.cos(a0):.6f} {radius * math.sin(a0):.6f} 0.0585 "
                   f"{radius * math.cos(a1):.6f} {radius * math.sin(a1):.6f} 0.0585",
            size="0.0022",
            group="1",
            contype="0",
            conaffinity="0",
            mass="0",
            rgba="0.9 0.1 0.1 1",
        )
    _site(port, f"port_{index}_entry", "0 0 0.058")
    _site(port, f"port_{index}_bottom", "0 0 0.021")
