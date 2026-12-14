"""Dependency-light checks of the Suite 3 scene assets: neutral plug, coloured sockets, goal by lane only."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from optic.suite3 import build_assets


TASK_DIR = Path(build_assets.__file__).resolve().parent


class NeutralPlugAssetTests(unittest.TestCase):
    def test_plug_and_cord_have_only_neutral_visual_materials(self) -> None:
        cable = build_assets.make_cable()
        visuals = [geom for geom in cable.iter("geom") if geom.get("group") == "1"]
        self.assertTrue(visuals)
        self.assertFalse(any("color_sleeve" in geom.get("name", "") for geom in visuals))
        for geom in visuals:
            rgb = [float(value) for value in geom.attrib["rgba"].split()[:3]]
            self.assertLess(max(rgb) - min(rgb), 0.10, geom.get("name"))

    def test_checked_in_cable_xml_matches_generator(self) -> None:
        generated = build_assets.make_cable()
        ET.indent(generated, space="  ")
        expected = ET.tostring(generated, encoding="unicode") + "\n"
        self.assertEqual((TASK_DIR / "assets/dc_color_cable.xml").read_text(), expected)

    def test_panels_have_three_coloured_sockets(self) -> None:
        for path in (TASK_DIR / "assets/color_panel.xml", TASK_DIR / "ood_assets/color_panel_wide_65mm.xml"):
            names = {geom.get("name", "") for geom in ET.parse(path).getroot().iter("geom")}
            for lane in range(3):
                self.assertTrue(any(name.startswith(f"port_{lane}_color_") for name in names), (path.name, lane))

    def test_environment_goal_is_selected_by_lane_only(self) -> None:
        source = (TASK_DIR / "env.py").read_text()
        module = ast.parse(source)
        task_class = next(
            node
            for node in module.body
            if isinstance(node, ast.ClassDef) and node.name == "Libero_Color_Cable_Matching"
        )
        configure = next(
            node for node in task_class.body if isinstance(node, ast.FunctionDef) and node.name == "configure_episode"
        )
        self.assertEqual(
            [argument.arg for argument in configure.args.kwonlyargs],
            ["port_order", "target_lane", "cable_lane", "seed"],
        )
        self.assertNotIn("plug_color", source)
        self.assertNotIn("color_sleeve_visual", source)
        self.assertIn("self.insertion_lane() == self.target_lane", source)

    def test_bddl_language_does_not_reveal_goal(self) -> None:
        bddl = (TASK_DIR / "match_color_cable_to_panel.bddl").read_text()
        language = next(line for line in bddl.splitlines() if "(:language" in line).lower()
        for forbidden in ("matching", "red", "green", "blue", "left", "middle", "right"):
            self.assertNotIn(forbidden, language)


if __name__ == "__main__":
    unittest.main()
