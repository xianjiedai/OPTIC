"""Evaluation-only scene variants of Suite 3 (levels L2 and L3); never used for training data.

new_colours  the sockets take colours the policy never saw: Y(ellow), M(agenta), C(yan) instead of R/G/B
             (layouts are permutations of "YMC"); geometry, start disk and expert are unchanged (level L2).
wide_{p}mm   the socket pitch grows from 55 mm to p mm (ood_assets/color_panel_wide_{p}mm.xml): the outer
             sockets move to y = +-p mm, the
             middle socket stays, the backboard and foot widen by the same amount; colours (R/G/B), start disk and
             expert are unchanged. wide_65mm is the Suite 3 L3 scene.
apply() patches the already imported scene module in this process; the scene files stay untouched, so a variant is
identified by its name plus describe()'s file hashes, recorded with every episode and evaluation.
"""
from __future__ import annotations

import hashlib
import itertools
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
NEW_COLOUR_RGBA = {"Y": (0.95, 0.80, 0.08, 1.0), "M": (0.80, 0.12, 0.80, 1.0), "C": (0.08, 0.78, 0.85, 1.0)}
VARIANTS = ("new_colours",)
WIDE_NAME = re.compile(r"wide_(\d+)mm")
_applied: str | None = None


def _panel_xml(name: str) -> Path:
    return HERE / f"ood_assets/color_panel_{name}.xml"


def apply(name: str | None) -> None:
    global _applied
    if name is None or name == _applied:  # a worker that evaluates several cases applies its variant once
        return
    if name not in VARIANTS and not WIDE_NAME.fullmatch(name):
        raise ValueError(f"Unknown scene variant {name!r}")
    if _applied not in (None, name):
        raise RuntimeError(f"Variant {_applied} already applied in this process")
    from optic.libero import configure_libero_import
    configure_libero_import()
    import optic.suite3.env as scene
    if name == "new_colours":
        scene.COLOR_RGBA.update(NEW_COLOUR_RGBA)
        extra = tuple("".join(p) for p in itertools.permutations("YMC"))
        scene.PORT_ORDERS = tuple(dict.fromkeys((*scene.PORT_ORDERS, *extra)))
    else:
        panel = _panel_xml(name)
        if not panel.is_file():
            raise FileNotFoundError(f"Missing panel model: {panel}")
        scene.ColorPanel.asset_filename = str(panel)  # absolute: replaces ASSET_DIR / name
    _applied = name


def describe(name: str | None) -> dict | None:
    if name is None:
        return None
    files = [Path(__file__)] + ([] if name == "new_colours" else [_panel_xml(name)])
    wide = WIDE_NAME.fullmatch(name)
    return {"name": name, "file_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            **({"colours_rgba": NEW_COLOUR_RGBA} if name == "new_colours" else {}),
            **({"socket_pitch_m": int(wide.group(1)) / 1000} if wide else {})}


def valid_layout(layout: str, name: str | None) -> bool:
    return sorted(layout) == sorted("YMC" if name == "new_colours" else "RGB")
