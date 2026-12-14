"""The repository's benchmark files: the digests the converters pin, and the BPP pairs built from them, which equal
the pairs.json files the paper's BPP models were trained with."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
# sha256 of pairs.json of a complete conversion (python -m bpp_optic.convert) of the paper's BPP models
PAPER_PAIRS = {1: "31945d725eece48113570dfceff9cabc058bed6028c8f40fc7340e8734282437",
               2: "7182a2eecf75ca95884495502f55b7da4ca898c9c8ea27172a79925021a5cccd",
               3: "e6e7e82efcfb728abe9a00aebdc3cf65da8d9b92ec13c0f48a4f3995a8dce11a"}
# sha256 of [pairs, sharing types] (canonical JSON) of the paper's two-demonstration models
PAPER_TWO_DEMO = {1: "ba7f9843d3c4fda4218d4ab92458c91dc8aef6d1443c832a4ba1e32a803cfd84",
                  2: "d5200649018ef9e613193a1dd0ffe77b2231a75215a92135dafb30dd97fdcbaa"}


def load(relative: str) -> dict:
    return json.loads((REPOSITORY / relative).read_text())


@pytest.mark.parametrize("suite", [1, 2, 3])
def test_pairs_of_a_complete_conversion_equal_the_paper_runs(suite: int) -> None:
    from bpp_optic.convert import SUITES, pairs_digest, pairs_document
    document = load(SUITES[suite]["pairs"])
    assert pairs_digest(document) == SUITES[suite]["pairs_sha256"]
    tasks = {episode: episode for episode in range(SUITES[suite]["train_episodes"])}  # task index = episode index
    text = json.dumps(pairs_document(suite, document, tasks, complete=True)) + "\n"
    assert hashlib.sha256(text.encode()).hexdigest() == PAPER_PAIRS[suite]


@pytest.mark.parametrize("suite", [1, 2])
def test_two_demo_pairs_equal_the_paper_runs(suite: int) -> None:
    from bpp_optic.build_two_demo_pairs import CONDITION, TWO_DEMO, two_demo_document
    from bpp_optic.convert import SUITES, pairs_digest
    relative, digest = TWO_DEMO[suite]
    manifest = load(relative)
    assert list(manifest["conditions"]) == [CONDITION] == ["two_demo"] and pairs_digest(manifest) == digest
    document = two_demo_document(suite, manifest)
    content = json.dumps([document["conditions"][CONDITION], document["types"]], sort_keys=True)
    assert hashlib.sha256(content.encode()).hexdigest() == PAPER_TWO_DEMO[suite]
    trained = set(range(SUITES[suite]["train_episodes"])) - set(manifest["left_out"])
    assert sorted(int(t) for t in document["conditions"][CONDITION]) == sorted(trained)


def test_the_trainer_reads_every_condition_of_the_pairs() -> None:
    from bpp_optic.convert import CONDITIONS, SUITES
    from bpp_optic.dataset import MODES
    for suite in (1, 2, 3):
        assert sorted(load(SUITES[suite]["pairs"])["conditions"]) == sorted(CONDITIONS)
    assert set(CONDITIONS) | {"two_demo"} == set(MODES)


def test_configuration_names_this_package() -> None:
    from omegaconf import OmegaConf
    config = REPOSITORY / "baselines/bpp/bpp_optic/config"
    task = OmegaConf.load(config / "task/optic_defaults.yaml")
    assert task.dataset._target_ == "bpp_optic.dataset.OpticPairDataset"
    assert task.shape_meta.prompt_chunk_n_actions == 10 and task.shape_meta.max_sequence_length == 500
    policy = OmegaConf.load(config / "optic_policy_dunetp.yaml")
    assert policy.dataloader.batch_size == 100 and task.dataset.prompts_per_batch == 4
    assert policy.training.num_epochs == 20 and policy.optimizer.lr == 5.0e-5 and policy.training.rollout_every == -1
