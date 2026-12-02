"""Suite 3 scoring helpers and scene variants; no simulator, GPU or data."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class Suite3(unittest.TestCase):
    def test_choice_classification(self):
        from optic.suite3.runner import classify
        colour_case = {"view": "object", "target_lane": 2, "color_rule_answer": 2, "position_rule_answer": 0}
        self.assertEqual(classify(2, colour_case), "color_rule")
        self.assertEqual(classify(0, colour_case), "position_rule")
        self.assertEqual(classify(1, colour_case), "other")
        self.assertEqual(classify(None, colour_case), "none")
        self.assertEqual(classify(1, {"view": "match", "target_lane": 1}), "correct")

    def test_variant_layouts(self):
        from optic.suite3.ood_variants import valid_layout
        self.assertTrue(valid_layout("CYM", "new_colours"))
        self.assertFalse(valid_layout("RGB", "new_colours"))
        self.assertTrue(valid_layout("BRG", "wide_65mm"))


if __name__ == "__main__":
    unittest.main()
