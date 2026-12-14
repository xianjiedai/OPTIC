from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("robosuite")

from optic.libero import configure_libero_import

configure_libero_import()
pytest.importorskip("libero", reason="LIBERO source not found: set LIBERO_SRC")

from libero.libero.envs.bddl_base_domain import TASK_MAPPING  # noqa: E402

from optic.suite2.scene.env import BIN_NAMES, CANDY_GROUPS, CUP_NAMES  # noqa: E402

Scene = TASK_MAPPING["libero_pour_three_candy_tabletop"]


class FakeScene:
    """Every candy at one point; which volumes hold that point is set per test."""

    def __init__(self, in_cups: set[str], in_bins: set[str]):
        self.in_cups, self.in_bins = in_cups, in_bins

    def body_position(self, name: str) -> np.ndarray:
        return np.zeros(3)

    def _inside_cup(self, position: np.ndarray, cup_name: str) -> bool:
        return cup_name in self.in_cups

    def _inside_bin(self, position: np.ndarray, bin_name: str) -> bool:
        return bin_name in self.in_bins


def test_candy_in_a_cup_lowered_into_a_bin_stays_with_the_cup() -> None:
    row = Scene.inventory(FakeScene({CUP_NAMES["A"]}, {BIN_NAMES["M"]}))["A"]
    assert row["cup_A"] == len(CANDY_GROUPS["A"])
    assert row["bin_M"] == 0


def test_candy_out_of_every_cup_counts_in_the_bin() -> None:
    row = Scene.inventory(FakeScene(set(), {BIN_NAMES["M"]}))["A"]
    assert row["bin_M"] == len(CANDY_GROUPS["A"])
    assert row["cup_A"] == 0
