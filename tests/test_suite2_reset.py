"""Suite 2 scene models: recorded asset paths resolve to the bundled, LIBERO and robosuite files; geometry is kept."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from optic.suite2.reset import remap_model_assets


def test_recorded_asset_paths_resolve_and_geometry_is_kept(tmp_path: Path) -> None:
    package, libero, robosuite = tmp_path / "optic", tmp_path / "LIBERO", tmp_path / "robosuite"
    texture = package / "suite2/scene/assets/textures/seigaiha_c_panel_00.png"
    floor = libero / "libero/libero/assets/textures/floor.png"
    mesh = robosuite / "models/assets/robots/panda/meshes/link1.stl"
    for path in (texture, floor, mesh):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"asset")
    xml = ('<mujoco><asset><texture name="blue" file="/optic/suite2/scene/assets/textures/seigaiha_c_panel_00.png"/>'
           '<texture name="floor" file="/recorded/LIBERO/libero/libero/assets/textures/floor.png"/>'
           '<mesh name="arm" file="/recorded/site-packages/robosuite/models/assets/robots/panda/meshes/link1.stl"/></asset>'
           '<worldbody><geom name="collision" type="box" size="1 2 3" contype="1" conaffinity="1" rgba=".1 .2 .3 1"/>'
           '</worldbody></mujoco>')
    digests = {texture.name: hashlib.sha256(b"asset").hexdigest()}
    resolved, mappings = remap_model_assets(xml, package_root=package, libero_root=libero, robosuite_root=robosuite,
                                            expected_texture_hashes=digests)
    before, after = ET.fromstring(xml), ET.fromstring(resolved)
    assert before.find("worldbody/geom").attrib == after.find("worldbody/geom").attrib
    assert after.find("asset/texture").get("file") == str(texture.resolve())
    assert len(mappings) == 3
    with pytest.raises(ValueError):
        remap_model_assets(xml, package_root=package, libero_root=libero, robosuite_root=robosuite,
                           expected_texture_hashes={texture.name: "incorrect"})
