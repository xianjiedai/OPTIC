"""The repository's benchmark files: the training pairs the converter pins, which equal the pairs the paper's
Instant-Fold models were trained with, and the support episodes the renderer selects for the evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
# sha256 of the "conditions" block (canonical JSON) of pairs.json of the paper's Instant-Fold training stores
PAPER_PAIRS = {1: "6f02b2de2f7203fc01263788b19e53baba73218360652132271935683c9c35a1",
               2: "0e327d8f0abe5e2a02ce359faf6d7010d2413b31286031cd8727ecabf6226d54",
               3: "a133221992be37a4ae9ca06fc6fb34c04ac9f252970ed0bda0e09542390c5d9f"}
SUPPORTS = {1: 72, 2: 457, 3: 426}  # distinct support episodes of the benchmark cases


@pytest.mark.parametrize("suite", [1, 2, 3])
def test_training_pairs_equal_the_paper_runs(suite: int) -> None:
    from ifold_optic.convert import CONDITIONS, SUITES, pairs_digest
    document = json.loads((REPOSITORY / SUITES[suite]["pairs"]).read_text())
    assert pairs_digest(document) == SUITES[suite]["pairs_sha256"]
    # what convert() writes for a complete conversion: every target with its bank, keyed by the target as text
    pairs = {c: {str(e["target_episode"]): list(e["supports"]) for e in document["conditions"][c]} for c in CONDITIONS}
    assert all(len(pairs[c]) == SUITES[suite]["train_episodes"] for c in CONDITIONS)
    canonical = json.dumps(pairs, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode()).hexdigest() == PAPER_PAIRS[suite]


@pytest.mark.parametrize("suite", [1, 2, 3])
def test_support_episodes_of_the_benchmark(suite: int) -> None:
    from ifold_optic.render import support_episodes
    supports = support_episodes(suite)
    assert len(supports) == SUPPORTS[suite]
    if suite == 1:  # Suite 1 supports are test episodes (the targets' groups and the match supports)
        assert min(supports) >= 2015
