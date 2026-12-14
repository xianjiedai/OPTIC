from __future__ import annotations

from optic.suite2.runner import CandyScore


def inventory(**moved) -> dict:
    """Every cup holds its nine candies except the moves given as cup_place=count, e.g. A_bin_M=7."""
    result = {cup: {**{f"cup_{c}": 0 for c in "ABC"}, **{f"bin_{b}": 0 for b in "MNO"}, "elsewhere": 0}
              for cup in "ABC"}
    for cup in "ABC":
        result[cup][f"cup_{cup}"] = 9
    for key, count in moved.items():
        cup, place = key.split("_", 1)
        result[cup][place] += count
        result[cup][f"cup_{cup}"] -= count
    return result


def test_selected_cup_first_succeeds() -> None:
    score = CandyScore("A", "P")
    assert not score.observe(inventory(), 0)
    assert not score.observe(inventory(A_bin_O=6), 1)
    assert score.observe(inventory(A_bin_O=7, B_elsewhere=1), 2)
    assert score.result() == {"success": True, "success_loose": True, "target_step": 2,
                              "other_cup_spill_step": None, "first_poured_cup": "A", "max_selected_in_receiver": 7}


def test_another_cup_poured_first_fails() -> None:
    score = CandyScore("A", "M")
    score.observe(inventory(), 0)
    score.observe(inventory(B_bin_M=5), 1)
    assert score.observe(inventory(B_bin_M=5, A_bin_M=8), 2)
    result = score.result()
    assert (result["success"], result["success_loose"], result["first_poured_cup"]) == (False, True, "B")
