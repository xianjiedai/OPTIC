"""Protocol contracts of optic.evaluate (3 tests x L1-L3 x 60 cases per suite); no simulator, GPU or data."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from optic import evaluate  # noqa: E402


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


class Protocol(unittest.TestCase):
    def test_every_suite_has_nine_cells_of_60_distinct_cases(self):
        for suite in (1, 2, 3):
            cells = evaluate.cells(suite)
            self.assertEqual(sorted(cells), sorted((t, l) for t in evaluate.TESTS for l in evaluate.LEVELS))
            ids = [json.loads(line)["evaluation_job_id"] for cell in cells.values() for line in cell["lines"]]
            self.assertEqual((len(ids), len(set(ids))), (540, 540), suite)

    def test_suite1_levels_are_tiers_abc(self):
        for (test, level), cell in evaluate.cells(1).items():
            cases = [json.loads(line) for line in cell["lines"]]
            self.assertEqual({(c["view"], c["tier"]) for c in cases}, {(test, "ABC"[int(level[1]) - 1])})

    def test_suite2_reserved_routes_hold_seen_identity_pairs(self):
        cases = jsonl(ROOT / "benchmarks/suite2/cases.jsonl")
        seen = {tuple(c["task_tuple"]) for c in cases if c["group"] == "seen"}
        reserved = {tuple(c["task_tuple"]) for c in cases if c["group"] == "reserved"}
        self.assertEqual(len(reserved), 6)
        for cup, receiver, source_slot, destination in reserved:
            same_pair = [t for t in seen if t[:2] == (cup, receiver)]
            self.assertEqual(len(same_pair), 1)
            self.assertNotEqual(same_pair[0][2], source_slot)
            self.assertNotEqual(same_pair[0][3], destination)

    def test_rounds_move_only_the_seed_fields(self):
        for suite, fields in evaluate.SEED_FIELDS.items():
            base = evaluate.cells(suite)
            for round_ in (1, 2):
                for key, cell in evaluate.cells(suite, round_).items():
                    for line, line0 in zip(cell["lines"], base[key]["lines"]):
                        case, case0 = json.loads(line), json.loads(line0)
                        for field in fields:
                            self.assertEqual(case[field], (case0[field] + 10000 * round_) % 2 ** 32)
                        self.assertEqual({k: v for k, v in case.items() if k not in fields},
                                         {k: v for k, v in case0.items() if k not in fields})
                    expected = base[key]["data"] + (f"_round{round_}" if suite == 3 else "")
                    self.assertEqual(cell["data"], expected)

    def test_suite3_l3_cases_follow_the_support_rule(self):
        orders = ("RGB", "GBR", "BRG", "GRB")
        all_cases = jsonl(ROOT / "benchmarks/suite3/cases_l3.jsonl")
        for test in evaluate.TESTS:
            cases = [c for c in all_cases if c["view"] == test]
            self.assertEqual(len(cases), 60)
            seeds = sorted({c["start_seed"] for c in cases})
            self.assertEqual(seeds, [8001, 8002, 8003, 8004, 8005])
            for c in cases:
                self.assertEqual((c["view"], c["tier"], c["scene_variant"], c["support_scene_variant"]),
                                 (test, "l3_65mm", "wide_65mm", "wide_65mm"))
                self.assertIn(c["port_order"], orders)
                self.assertEqual(c["policy_seed"], 31000 + seeds.index(c["start_seed"]))
                same_colour, same_lane = c["support_color"] == c["target_color"], c["support_lane"] == c["target_lane"]
                self.assertEqual((same_colour, same_lane), {"match": (True, True), "object": (True, False),
                                                            "location": (False, True)}[test])
                self.assertEqual(c["position_rule_answer"], c["support_lane"])
                self.assertEqual(c["color_rule_answer"], c["port_order"].index(c["support_color"]))
                self.assertTrue(min(c["target_episode"], c["support_episode"]) >= 1080)  # test episodes

    def test_suite3_l3_panel_is_the_generated_65mm_panel(self):
        from optic.suite3 import ood_variants
        description = ood_variants.describe("wide_65mm")
        self.assertEqual(description["socket_pitch_m"], 0.065)
        self.assertEqual(description["file_sha256"]["color_panel_wide_65mm.xml"],
                         "94ec00d9bb912bc2d84f7c86b52e63cb3f2fa2fad839b7170bb2447aad9c89c2")

    def test_step_limit_applies_to_the_first_placement(self):
        self.assertTrue(evaluate.scored_success({"success": True, "first_placed_step": 308}, 308))
        self.assertFalse(evaluate.scored_success({"success": True, "first_placed_step": 309}, 308))
        self.assertTrue(evaluate.scored_success({"success": True, "first_placed_step": 320}, None))
        self.assertFalse(evaluate.scored_success({"success": False, "first_placed_step": 10}, 308))

    def test_suite1_step_limits_cover_only_long_supports(self):
        path = ROOT / "benchmarks/suite1/context_step_limits.json"
        limits = json.loads(path.read_text())
        index = evaluate.case_index(1)
        for case_id, row in limits["cases"].items():
            self.assertIn(case_id, index)
            self.assertEqual(row["step_limit"], limits["context_frames"] - row["support_frames"])
            self.assertLess(row["step_limit"], 326)

    def test_mode_token(self):
        self.assertEqual([evaluate.mode_for(t, "test") for t in evaluate.TESTS], [0, 0, 1])
        self.assertEqual({evaluate.mode_for(t, "1") for t in evaluate.TESTS}, {1})


if __name__ == "__main__":
    unittest.main()
