"""Exact restore of a recorded Suite 2 start: scene model assets, full simulator state, policy state."""
from __future__ import annotations

import hashlib
from importlib.util import find_spec
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

FILE_ATTRIBUTES = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")
# The scene models name the bundled textures "/optic/suite2/<scene|base>/..."; they resolve to the files of this package.
RECORDED_PREFIX = "/optic/"


def robot_state(obs: dict) -> np.ndarray:
    quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(max(0.0, 1.0 - quat[3] ** 2))
    angle = np.zeros(3) if denominator < 1e-8 else quat[:3] * (2 * np.arccos(quat[3]) / denominator)
    result = np.concatenate((obs["robot0_eef_pos"], angle, obs["robot0_gripper_qpos"])).astype(np.float32)
    if result.shape != (8,) or not np.isfinite(result).all():
        raise ValueError("Expected finite XYZ/axis-angle/gripper state with shape (8,)")
    return result


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _under_root(root: Path, tail: str, variants: tuple[str, ...]) -> Path:
    if ".." in Path(tail).parts:
        raise ValueError(f"Asset suffix escapes the selected root: {tail}")
    candidates = [root / variant / tail for variant in variants]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Asset {tail!r} not found under {root}; checked {candidates}")


def remap_model_assets(
    xml: str, *, package_root: Path | None, libero_root: Path | None, robosuite_root: Path | None,
    asset_maps: tuple[tuple[str, Path], ...] = (), relative_root: Path | None = None,
    expected_texture_hashes: dict[str, str] | None = None,
) -> tuple[str, list[dict]]:
    """Resolve known source prefixes using local roots; preserve every other XML value."""
    if robosuite_root is None:
        spec = find_spec("robosuite")
        if spec is not None and spec.origin:
            robosuite_root = Path(spec.origin).resolve().parent
    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    directories = {} if compiler is None else {key: compiler.get(key, "") for key in ("meshdir", "texturedir")}
    changes = []
    for element in root.iter():
        for key in FILE_ATTRIBUTES:
            original = element.get(key)
            if not original:
                continue
            normalized = original.replace("\\", "/")
            directory = directories.get("meshdir" if element.tag == "mesh" else "texturedir", "")
            if not Path(normalized).is_absolute() and directory:
                normalized = str(Path(directory) / normalized).replace("\\", "/")
            target = None
            for prefix, replacement in sorted(asset_maps, key=lambda pair: len(pair[0]), reverse=True):
                prefix = prefix.replace("\\", "/").rstrip("/")
                if normalized == prefix or normalized.startswith(prefix + "/"):
                    target = _under_root(replacement, normalized[len(prefix):].lstrip("/"), ("",))
                    break
            if target is None and package_root is not None and RECORDED_PREFIX in normalized:
                target = _under_root(package_root, normalized.split(RECORDED_PREFIX, 1)[1], ("",))
            if target is None and libero_root is not None and "/libero/assets/" in normalized:
                target = _under_root(libero_root, normalized.rsplit("/libero/assets/", 1)[1],
                                     ("libero/libero/assets", "libero/assets", "assets"))
            if target is None and robosuite_root is not None and "/robosuite/" in normalized:
                target = _under_root(robosuite_root, normalized.rsplit("/robosuite/", 1)[1], ("", "robosuite"))
            if target is None:
                candidate = Path(normalized).expanduser()
                if not candidate.is_absolute() and relative_root is not None:
                    candidate = relative_root / candidate
                if not candidate.is_file():
                    raise FileNotFoundError(f"Missing asset {original!r}; supply local root arguments or --asset-map FROM=TO")
                target = candidate.resolve()
            if expected_texture_hashes and element.tag == "texture" and target.name in expected_texture_hashes:
                if digest(target) != expected_texture_hashes[target.name]:
                    raise ValueError(f"Recorded texture hash mismatch: {target}; use matching snapshot assets")
            element.set(key, str(target))
            changes.append({"tag": element.tag, "attribute": key, "original": original, "resolved": str(target)})
    if compiler is not None:
        for key in ("meshdir", "texturedir"):
            compiler.attrib.pop(key, None)
    return ET.tostring(root, encoding="unicode"), changes


def restore(env: Any, xml: str, state: Any) -> dict:
    """Refresh controller goals at the restored pose; never add settling actions."""
    state = np.asarray(state, dtype=np.float64)
    if state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("Exact reset requires a finite float64 simulator vector")
    env.reset_from_xml_string(xml)
    expected = 1 + env.sim.model.nq + env.sim.model.nv + env.sim.model.na
    if len(state) != expected:
        raise ValueError(f"Recorded state width {len(state)} != compiled model {expected}")
    observation = env.set_init_state(state.copy())
    for robot in env.env.robots:
        robot.controller.update(force=True)
        robot.controller.reset_goal()
    actual = np.asarray(env.get_sim_state(), dtype=np.float64)
    if not np.array_equal(actual, state):
        raise ValueError(f"Full simulator reset differs: max_abs={np.max(np.abs(actual - state))}")
    return observation
