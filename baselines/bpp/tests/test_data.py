"""Converter, trainer and server on the small OPTIC-layout dataset: the replay buffer and pairs, and the consistency
checks of python -m bpp_optic.check (training prompt = server prompt, training observation = server observation,
batches follow the pairs, two-support prompts, input ablations)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest


def run_check(monkeypatch, converted, data, *options: str) -> None:
    from bpp_optic import check
    monkeypatch.setattr(sys, "argv", ["check", "--converted", str(converted), "--data", str(data), *options])
    check.main()


def test_actions_round_trip() -> None:
    from bpp_optic.common import action_from_bpp, action_to_bpp
    rng = np.random.default_rng(0)
    actions = np.concatenate([rng.uniform(-1, 1, (500, 6)), rng.choice([-1.0, 1.0], (500, 1))], 1).astype(np.float32)
    assert action_to_bpp(actions).shape == (500, 10)
    assert np.abs(action_from_bpp(action_to_bpp(actions)) - actions).max() < 1e-5


def test_training_episodes_come_from_the_split_in_scenes(small_suite) -> None:
    from bpp_optic.convert import train_episodes
    episodes = train_episodes(small_suite["suite"], small_suite["data"])
    assert [index for index, _ in episodes] == list(range(len(small_suite["lengths"])))
    assert episodes[2][1].name == "episode_000002.parquet" and episodes[2][1].parent.name == "chunk-000"


def test_replay_buffer_and_pairs(converted, small_suite) -> None:
    import zarr
    from bpp_optic.common import read_episode
    from bpp_optic.convert import train_episodes
    receipt = json.loads((converted / "receipt.json").read_text())
    assert receipt["episodes"] == len(small_suite["lengths"]) and receipt["frames"] == sum(small_suite["lengths"])
    assert receipt["training_pairs"] == "benchmarks/suite1/training_pairs.json"
    root = zarr.open(str(converted / "replay.zarr"), mode="r")
    assert root["meta"]["episode_ends"][:].tolist() == np.cumsum(small_suite["lengths"]).tolist()
    assert root["meta"]["source_episode_index"][:].tolist() == list(range(len(small_suite["lengths"])))
    start = small_suite["lengths"][0]
    episode = read_episode(train_episodes(small_suite["suite"], small_suite["data"])[1][1])
    for key, value in episode.items():
        assert np.array_equal(root["data"][key][start:start + len(value)], value), key
    pairs = json.loads((converted / "pairs.json").read_text())
    for rule, rows in small_suite["pairs"]["conditions"].items():
        assert pairs["conditions"][rule] == {str(row["target_episode"]): row["supports"] for row in rows}


@pytest.mark.parametrize("condition", ["match", "object", "location", "unified"])
def test_trainer_and_server_see_the_same_inputs(monkeypatch, converted, small_suite, condition) -> None:
    run_check(monkeypatch, converted, small_suite["data"], "--condition", condition)


@pytest.mark.parametrize("ablation", [("--zero-state", "all"), ("--zero-image", "all")])
def test_input_ablations_remove_only_their_stream(monkeypatch, converted, small_suite, ablation) -> None:
    run_check(monkeypatch, converted, small_suite["data"], "--condition", "location", *ablation)


def test_two_demo_pairs_and_prompts(monkeypatch, converted, small_suite, capsys) -> None:
    from bpp_optic import build_two_demo_pairs
    out = small_suite["root"] / "two_demo"
    if not (out / "receipt.json").exists():
        monkeypatch.setattr(sys, "argv", ["build", "--suite", "1", "--optic", str(small_suite["repository"]),
                                          "--base", str(converted), "--out", str(out)])
        build_two_demo_pairs.main()
    pairs = json.loads((out / "pairs.json").read_text())
    rows = small_suite["two_demo"]["conditions"]["two_demo"]
    assert list(pairs["conditions"]) == ["two_demo"] and pairs["supports_per_prompt"] == 2
    assert pairs["conditions"]["two_demo"] == {str(row["target_episode"]): row["pairs"] for row in rows}
    assert (out / "replay.zarr").resolve() == (converted / "replay.zarr").resolve()
    run_check(monkeypatch, out, small_suite["data"], "--condition", "two_demo", "--supports-per-prompt", "2")
    assert "5. target" in capsys.readouterr().out


def test_two_demo_model_has_mode_0() -> None:
    from bpp_optic.dataset import MODES
    assert MODES == {"match": 0, "object": 0, "location": 1, "two_demo": 0}


def test_pinned_digests_refuse_other_pairs(small_suite, tmp_path, monkeypatch) -> None:
    from bpp_optic import convert
    monkeypatch.setitem(convert.SUITES, 1, {**convert.SUITES[1], "pairs_sha256": "0" * 64})
    with pytest.raises(ValueError, match="differ from the benchmark"):
        convert.convert(1, small_suite["data"], small_suite["repository"], tmp_path / "out", None, workers=1)
