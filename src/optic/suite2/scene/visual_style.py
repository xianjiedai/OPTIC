"""Downloaded Seigaiha cup artwork and scanned oak surfaces for LIBERO."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


STYLE_NAME = "seigaiha_ceramic_and_oak"
CUP_COLORS = {
    "A": {"name": "red", "finish": "terracotta_seigaiha", "rgba": (0.7255, 0.3176, 0.2118, 1.0)},
    "B": {"name": "green", "finish": "sage_seigaiha", "rgba": (0.2235, 0.4549, 0.3765, 1.0)},
    "C": {"name": "blue", "finish": "blue_seigaiha", "rgba": (0.2549, 0.4235, 0.5804, 1.0)},
}
BIN_COLORS = {
    "M": {"name": "yellow", "finish": "honey_oak", "rgba": (1.0, 0.86, 0.52, 1.0)},
    "N": {"name": "cyan", "finish": "sea_glass_oak", "rgba": (0.49, 0.84, 0.98, 1.0)},
    "O": {"name": "purple", "finish": "heather_oak", "rgba": (0.80, 0.61, 0.87, 1.0)},
}


IVORY_RGBA = (0.98, 0.94, 0.85, 1.0)
TEXTURE_ROOT = Path(__file__).resolve().parent / "assets/textures"


def _texture_path(filename: str) -> Path:
    texture = TEXTURE_ROOT / filename
    if not texture.is_file():
        raise FileNotFoundError(f"Missing bundled render texture: {texture}")
    return texture


def wood_texture_path() -> Path:
    return _texture_path("oak_veneer_01_diff_1k.png")


def style_manifest() -> dict:
    provenance = json.loads(_texture_path("provenance.json").read_text())
    generated = json.loads(_texture_path("derived_manifest.json").read_text())
    return {
        "preset": STYLE_NAME,
        "cups": "satin glazed ceramic with continuous Seigaiha waves and matching colored rims",
        "cup_pattern": {"wall_segments": 16, "motif": "Seigaiha", "same_pattern_for_all_cups": True,
                        "derived_manifest_sha256": hashlib.sha256(_texture_path("derived_manifest.json").read_bytes()).hexdigest()},
        "receivers": "scanned natural oak-grain floors with honey, sea-glass and heather tinted-wood edges",
        "palette": {"cups": CUP_COLORS, "receivers": BIN_COLORS},
        "style_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "downloaded_assets": provenance["assets"],
        "texture_files_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(TEXTURE_ROOT.glob("*.png"))
        },
        "preparation": generated["method"],
    }


def _rgba(values) -> str:
    return " ".join(f"{value:.5f}" for value in values)


def _material(asset, name, rgba, texture=None, *, repeat="1 1", emission=0.0) -> str:
    attributes = {"name": name, "rgba": _rgba(rgba), "specular": "0.15", "shininess": "0.22",
                  "emission": str(emission)}
    if texture is not None:
        attributes.update(texture=texture, texrepeat=repeat, texuniform="false")
    ET.SubElement(asset, "material", attributes)
    return name


def _style_surfaces(asset, geoms, prefix: str, role: str, slot: str) -> None:
    visual_geoms = [geom for geom in geoms if geom.get("group") == "1"]
    if not visual_geoms:
        raise ValueError(f"No visual surfaces found for {prefix}")
    if role == "cup":
        plain = _material(asset, prefix + "icil_ceramic_plain", (1.0, 1.0, 1.0, 1.0), emission=0.10)
        for geom in visual_geoms:
            name = geom.get("name", "")
            wall_index = None
            if "wall_" in name and name.endswith("_visual"):
                wall_index = int(name.split("wall_", 1)[1].split("_", 1)[0])
            if wall_index is not None:
                texture_name = prefix + f"icil_seigaiha_{wall_index:02d}_texture"
                # Every existing panel's local+X face points outwards. Plain
                # other cube faces keep the cup's interior free of decoration.
                ET.SubElement(asset, "texture", {
                    "name": texture_name, "type": "cube", "width": "256", "height": "256",
                    "fileright": str(_texture_path(f"seigaiha_{slot.lower()}_panel_{wall_index:02d}.png")),
                    **{face: str(_texture_path("plain_ivory.png")) for face in
                       ("fileleft", "fileup", "filedown", "filefront", "fileback")},
                    "rgb1": _rgba(IVORY_RGBA[:3]),
                })
                material = _material(asset, prefix + f"icil_seigaiha_{wall_index:02d}",
                                     (1.0, 1.0, 1.0, 1.0), texture_name, emission=0.10)
                geom.set("rgba", "1 1 1 1")
                geom.set("material", material)
            else:
                color = CUP_COLORS[slot]["rgba"] if "lip_" in name else IVORY_RGBA
                geom.set("rgba", _rgba(color))
                geom.set("material", plain)
    elif role == "receiver":
        floor_texture = prefix + "icil_wood_floor_texture"
        wall_texture = prefix + "icil_wood_wall_texture"
        ET.SubElement(asset, "texture", {"name": floor_texture, "type": "2d", "file": str(wood_texture_path())})
        ET.SubElement(asset, "texture", {"name": wall_texture, "type": "cube", "file": str(wood_texture_path())})
        floor = _material(asset, prefix + "icil_wood_floor", (1.0, 1.0, 1.0, 1.0), floor_texture)
        walls = _material(asset, prefix + "icil_wood_walls", (1.0, 1.0, 1.0, 1.0), wall_texture)
        for geom in visual_geoms:
            is_floor = "floor_visual" in geom.get("name", "")
            geom.set("rgba", "1 1 1 1" if is_floor else _rgba(BIN_COLORS[slot]["rgba"]))
            geom.set("material", floor if is_floor else walls)
    else:
        raise ValueError(f"Unknown surface role: {role}")


def style_object(obj, role: str, slot: str) -> None:
    """Attach prefixed render materials before LIBERO merges object assets."""
    _style_surfaces(obj.asset, list(obj.get_obj().iter("geom")), obj.naming_prefix, role, slot)


def styled_model_xml(xml: str) -> str:
    """Restyle an existing scene XML while preserving all physical elements."""
    root = ET.fromstring(xml)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    # Allow restyling a model that already contains this preset.
    for child in list(asset):
        if "_icil_" in child.get("name", ""):
            asset.remove(child)
    all_geoms = list(root.find("worldbody").iter("geom"))
    for role, object_type, slots in (("cup", "candy_cup", "ABC"), ("receiver", "receiving_bin", "MNO")):
        for slot in slots:
            prefix = f"{object_type}_{slot.lower()}_"
            geoms = [geom for geom in all_geoms if geom.get("name", "").startswith(prefix)]
            _style_surfaces(asset, geoms, prefix, role, slot)
    return ET.tostring(root, encoding="unicode")


def physics_fingerprint(model) -> str:
    """Hash physical model arrays; appearance assets and colors are excluded."""
    digest = hashlib.sha256()
    dimensions = (model.nq, model.nv, model.nu, model.nbody, model.ngeom, model.njnt)
    digest.update(str(dimensions).encode())
    fields = (
        "body_parentid", "body_pos", "body_quat", "body_mass", "body_inertia", "body_ipos", "body_iquat",
        "geom_type", "geom_bodyid", "geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity",
        "geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap", "geom_condim",
        "jnt_type", "jnt_bodyid", "jnt_pos", "jnt_axis", "jnt_range", "jnt_limited",
        "dof_damping", "dof_armature", "dof_frictionloss", "actuator_trnid", "actuator_gainprm",
        "actuator_biasprm", "actuator_dynprm", "actuator_ctrlrange", "actuator_forcerange",
    )
    for name in fields:
        digest.update(name.encode())
        digest.update(getattr(model, name).tobytes())
    digest.update(model.opt.gravity.tobytes())
    digest.update(str((model.opt.timestep, model.opt.integrator, model.opt.solver)).encode())
    return digest.hexdigest()
