"""The recipe reads OPTIC's training pairs, and the source lock pins the files the model is built from."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_source_lock_pins_the_model_files_by_content() -> None:
    import model_builder
    lock = json.loads((ROOT / "icrt_optic/_training/source_file_lock.json").read_text())
    for relative, digest in lock["files"].items():
        assert sha256(REPOSITORY / relative) == digest, relative
    assert lock["source_sha"] == model_builder.source_digest(lock["files"]) == model_builder.SOURCE_SHA


def test_recipe_reads_the_optic_training_pairs() -> None:
    recipe = json.loads((ROOT / "icrt_optic/config/recipe.json").read_text())
    arguments = recipe["trainer_arguments"]
    assert arguments[arguments.index("--seed") + 1] == "0" and arguments[arguments.index("--context") + 1] == "512"
    for suite in "123":
        spec = recipe["suites"][suite]
        assert (spec["collection"], spec["supports"]) == (f"suite{suite}", f"benchmarks/suite{suite}/training_pairs.json")
        assert sha256(REPOSITORY / spec["supports"]) == spec["supports_sha256"]
        if "two_demo" in spec:
            assert sha256(REPOSITORY / spec["two_demo"]["supports"]) == spec["two_demo"]["supports_sha256"]
    assert recipe["suites"]["2"]["two_demo"]["context"] == 1024 and "two_demo" not in recipe["suites"]["3"]
