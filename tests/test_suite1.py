from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from optic.suite1.runner import (COLLECTION_COMPILER, first_placed_class, portable_xml, resolve_objects,
                                 support_path, yaw_quaternion)

CASE = {"target_instance": "mug", "location_rule_answer": "carrot"}


@pytest.mark.parametrize("first, expected", [(None, None), ("mug", "target"), ("carrot", "location_rule"),
                                             ("drink", "other"), (["carrot", "mug"], "several")])
def test_first_placed_class(first, expected) -> None:
    assert first_placed_class(first, CASE) == expected


def test_yaw_quaternion_turns_about_world_z() -> None:
    turned = yaw_quaternion(np.array([1.0, 0.0, 0.0, 0.0]), np.pi / 2)
    assert np.allclose(turned, [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    tilted = np.array([0.9, 0.1, 0.3, 0.2]) / np.linalg.norm([0.9, 0.1, 0.3, 0.2])
    assert np.isclose(np.linalg.norm(yaw_quaternion(tilted, 0.03)), 1.0)


def test_portable_xml_adds_the_collection_compiler(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/cup.obj").write_text("v 0 0 0\n")
    model = tmp_path / "scene.xml"
    model.write_text('<mujoco><asset><mesh file="assets/cup.obj"/></asset></mujoco>')
    attributes = dict(item.split("=", 1) for item in COLLECTION_COMPILER.split(";"))
    xml = portable_xml(model, tmp_path, attributes)
    assert '<compiler inertiagrouprange="0 0" autolimits="true" />' in xml
    assert str((tmp_path / "assets/cup.obj").resolve()) in xml
    model.write_text('<mujoco><asset><mesh file="../outside.obj"/></asset></mujoco>')
    (tmp_path.parent / "outside.obj").write_text("v 0 0 0\n")
    with pytest.raises(FileNotFoundError):
        portable_xml(model, tmp_path, attributes)


def test_resolve_objects_names_bodies_by_instance() -> None:
    assert resolve_objects(["a_main", "b_main"], ["a", "b"]) == {"a": "a_main", "b": "b_main"}
    with pytest.raises(ValueError):
        resolve_objects(["a_main", "c_main"], ["a", "b"])


def test_support_path_finds_the_episode_and_checks_its_digest(tmp_path: Path) -> None:
    episode = tmp_path / "data/chunk-002/episode_002087.parquet"
    episode.parent.mkdir(parents=True)
    episode.write_bytes(b"support")
    case = {"support_episode": 2087, "support_parquet_sha256": hashlib.sha256(b"support").hexdigest(),
            "second_support_episode": 2087, "second_support_parquet_sha256": "0" * 64}
    assert support_path(case, tmp_path) == episode.resolve()
    with pytest.raises(ValueError, match="digest"):
        support_path(case, tmp_path, "second_support")
