"""Two-demonstration pairs (python -m icrt_optic.training --two-demo): joining, masks, pair rows and commands."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "icrt_optic/_training"), str(ROOT)]

from action_codec import select_codec  # noqa: E402
from pair_data import PairRow, RawEpisode, join_pair  # noqa: E402
from action_supervision import pair_source_mask  # noqa: E402

from icrt_optic.training import TWO_DEMO, command, context_of, two_demo_rows, two_demo_spec  # noqa: E402

select_codec("delta", fps=10)


def episode(length: int, value: int) -> RawEpisode:
    rng = np.random.default_rng(value)
    return RawEpisode(images=np.full((length, 2, 4, 4, 3), value, np.uint8),
                      state=rng.random((length, 8), dtype=np.float32), actions=rng.random((length, 7), dtype=np.float32),
                      source_num_frames=length, source_fps=10, stride=1, frame_indices=np.arange(length))


def test_two_supports_keep_their_own_eos_and_labels() -> None:
    first, second, target = episode(5, 1), episode(7, 2), episode(6, 3)
    joined = join_pair((first, second), target)
    assert joined["observation"].shape[0] == 18 and joined["prompt_mask"].tolist() == [0] * 12 + [1] * 6
    assert np.flatnonzero(joined["action"][:, 0, -1]).tolist() == [4, 11, 17]
    assert np.allclose(joined["proprio"][4], first.state[4]) and np.allclose(joined["proprio"][5, 0], second.state[0])
    single = join_pair(first, target)
    assert all(np.array_equal(single[key], join_pair((first,), target)[key]) for key in single)
    mask = pair_source_mask(np.ones(12, bool), np.ones(6, bool), 32)
    assert mask[:12].sum() == 0 and mask[12:18].all() and mask[18:].sum() == 0


def test_pair_row_support_keys() -> None:
    row = dict(suite_id=1, mode="match", mode_id=0, target_dataset="d", target_episode=1, support_dataset="d",
               support_episode=2, pair_id="x", pass_index=0)
    assert PairRow.from_dict(row).support_keys == (("d", 2),)
    assert PairRow.from_dict({**row, "second_support_episode": 3}).support_keys == (("d", 2), ("d", 3))
    with pytest.raises(ValueError):
        PairRow.from_dict({**row, "second_support_episode": 2})


def test_the_benchmark_two_demo_pairs_list_the_condition_the_rows_read() -> None:
    optic = Path(__file__).resolve().parents[3]
    for suite in (1, 2):
        pairs = json.loads((optic / f"benchmarks/suite{suite}/training_pairs_two_demo.json").read_text())
        assert list(pairs["conditions"]) == [TWO_DEMO]


def test_two_demo_rows_carry_the_type_and_mode_token_0() -> None:
    supports = {"conditions": {"two_demo": [
        {"target_episode": 0, "pairs": [[1, 2], [2, 3]], "types": ["share_object", "share_both"]}]}}
    lengths = {0: 100, 1: 150, 2: 200, 3: 200}
    rows = two_demo_rows(1, {"dataset": "suite1"}, supports, lengths, {0, 1, 2, 3}, 2, context=512)
    assert {(r["mode"], r["mode_id"]) for r in rows} == {("match", 0)}
    assert [(r["support_episode"], r["second_support_episode"]) for r in rows] == [(1, 2), (2, 3)]
    assert [r["sharing_type"] for r in rows] == ["share_object", "share_both"]
    assert rows[1]["pair_id"] == "s1-two_demo-p01-t0000-s0002-s0003"
    with pytest.raises(ValueError, match="exceeds the context"):
        two_demo_rows(1, {"dataset": "suite1"}, supports, lengths, {0, 1, 2, 3}, 2, context=450)
    with pytest.raises(ValueError, match="non-Train"):
        two_demo_rows(1, {"dataset": "suite1"}, supports, lengths, {0, 1, 2}, 2, context=512)


def test_two_demo_contexts_and_command() -> None:
    assert context_of(two_demo_spec(1)) == 512 and context_of(two_demo_spec(2)) == 1024
    with pytest.raises(ValueError):
        two_demo_spec(3)
    args = argparse.Namespace(nproc=8, python="python", suite=2, output=Path("/out"), models_root=Path("/m"),
                              vision_cache_gib=0, phase="complete", resume=False, seed=None, input_ablation="none")
    run = command(args, TWO_DEMO, Path("/view"))
    assert run[:5] == ["python", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8"]
    assert run[run.index("--context") + 1] == "1024" and run.count("--context") == 1
    assert run[run.index("--condition") + 1] == "match" and run[run.index("--pairs") + 1] == "/view/pairs_two_demo.jsonl"
    args.suite = 1
    assert command(args, TWO_DEMO, Path("/view"))[command(args, TWO_DEMO, Path("/view")).index("--context") + 1] == "512"
