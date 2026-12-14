"""The training pairs of benchmarks/suiteN/training_pairs.json, and their check before training.

The rule is "training pass p pairs each target with supports[p % K]". ContextFlow samples single frames, so every
(target, support) pair is expanded over all frames of the target and frames are drawn uniformly: every listed support
is used equally often in expectation. The unified model takes each target's object supports followed by its location
supports, in the order of the object rule's targets.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from contextflow_optic import suites


def load_rule(suite: int, rule: str) -> list[tuple[int, list[int]]]:
    document = json.loads(suites.pairs_path(suite).read_text())
    if rule not in document["conditions"]:
        raise ValueError(f"{rule!r} is not a rule of {suites.pairs_path(suite)}")
    return [(int(row["target_episode"]), [int(s) for s in row["supports"]]) for row in document["conditions"][rule]]


def load(suite: int, model: str) -> list[tuple[int, list[int]]]:
    """(target, supports) of a model: one rule's pairs, or for unified the object and then the location supports."""
    if model == "unified":
        location = dict(load_rule(suite, "location"))
        return [(target, supports + location[target]) for target, supports in load_rule(suite, "object")]
    if model not in ("match", "object", "location"):
        raise ValueError(f"model must be one of {suites.MODELS}, not {model!r}")
    return load_rule(suite, model)


def expand(pairs: list[tuple[int, list[int]]]) -> list[tuple[int, int]]:
    return [(target, support) for target, supports in pairs for support in supports]


def audit(suite: int, model: str, data: str | Path) -> dict:
    pairs = load(suite, model)
    train = set(suites.train_episodes(data))
    instructions = suites.instructions(data)
    targets = [t for t, _ in pairs]
    flat = expand(pairs)
    report = {
        "suite": suite,
        "model": model,
        "pairs_file": str(suites.pairs_path(suite).relative_to(suites.REPOSITORY)),
        "pairs_sha256": hashlib.sha256(suites.pairs_path(suite).read_bytes()).hexdigest(),
        "scenes_sha256": hashlib.sha256((Path(data) / "meta/scenes.jsonl").read_bytes()).hexdigest(),
        "train_episodes": len(train),
        "targets": len(targets),
        "unique_targets": len(set(targets)),
        "pairs": len(flat),
        "supports_per_target": {str(k): v for k, v in
                                sorted(collections.Counter(len(s) for _, s in pairs).items())},
        "self_pairs": sum(t == s for t, s in flat),
        "targets_outside_train": sum(t not in train for t in targets),
        "supports_outside_train": sum(s not in train for _, s in flat),
        "targets_without_instruction": sum(t not in instructions for t in targets),
        "match_pairs_with_different_instruction": sum(
            instructions[t] != instructions[s] for t, s in flat) if model == "match" else None,
    }
    problems = [k for k in ("self_pairs", "targets_outside_train", "supports_outside_train",
                            "targets_without_instruction") if report[k]]
    if report["unique_targets"] != report["targets"] or report["targets"] != len(train):
        problems.append("targets do not cover the training episodes exactly once")
    if report["match_pairs_with_different_instruction"]:
        problems.append("match_pairs_with_different_instruction")
    report["ok"] = not problems
    report["problems"] = problems
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=int, required=True, choices=suites.SUITES)
    parser.add_argument("--model", required=True, choices=suites.MODELS)
    parser.add_argument("--data", type=Path, required=True, help="the suite's data directory, e.g. DATA/suite3")
    args = parser.parse_args()
    report = audit(args.suite, args.model, args.data)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
