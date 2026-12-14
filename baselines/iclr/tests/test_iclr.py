"""CPU tests of the ICLR adapter: cameras, visual-trace labels, the trainer hooks and the model's trace token."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest

from icrt_optic import training as icrt_training
from iclr_optic import training as iclr_training
from iclr_optic.visual_trace import NUM_POINTS, OPTIC_CONVENTION, TraceLabels, episode_labels


@pytest.mark.parametrize("suite", (1, 2, 3))
def test_each_suite_has_a_pinhole_camera(suite: int) -> None:
    camera = iclr_training.camera(suite)
    rotation = np.asarray(camera["rotation"])
    assert {"position", "rotation", "fovy_deg", "image_size"} <= set(camera) and camera["image_size"] == 256
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)


def test_labels_are_five_points_from_the_step_to_the_episode_end() -> None:
    state = np.zeros((40, 8))
    state[:, 0], state[:, 1], state[:, 2] = np.linspace(-0.15, 0.15, 40), 0.1, 0.9
    labels = episode_labels(state, iclr_training.camera(3))
    assert labels.shape == (40, 2 * NUM_POINTS) and labels.dtype == np.float32
    assert np.allclose(labels[-1].reshape(NUM_POINTS, 2), labels[-1, :2])  # last step: all points are the last pixel
    assert np.allclose(labels[0, -2:], labels[-1, :2])  # the fifth point of step 0 is the episode's last pixel
    assert OPTIC_CONVENTION == "mirror_u"


def test_trace_labels_check_and_batch(tmp_path: Path) -> None:
    import json
    meta = {"dataset": "suite", "points": NUM_POINTS}
    np.savez(tmp_path / "labels.npz", meta=np.asarray(json.dumps(meta)),
             e0=np.full((3, 10), 0.1, np.float32), e1=np.full((2, 10), 0.2, np.float32))
    labels = TraceLabels(tmp_path / "labels.npz")
    row = argparse.Namespace(support_dataset="suite", support_episode=1, target_dataset="suite", target_episode=0)
    batch = labels.batch([row], 8)
    assert batch.shape == (1, 8, 10) and np.allclose(batch[0, :2], 0.2) and np.allclose(batch[0, 2:5], 0.1)
    assert np.allclose(batch[0, 5:], 0)


def test_the_trainer_subprocess_can_import_this_adapter() -> None:
    assert str(Path(iclr_training.__file__).resolve().parents[1]) in icrt_training.EXTRA_PYTHONPATH


def test_command_adds_the_labels_and_refuses_other_models() -> None:
    args = argparse.Namespace(nproc=1, python="python", suite=3, output=Path("/out"), models_root=Path("/m"),
                              vision_cache_gib=0, phase="complete", resume=False, seed=None, input_ablation="none",
                              two_demo=False)
    run = iclr_training.command(args, "match", Path("/view"))
    assert run[run.index("--visual-trace-labels") + 1] == "/view/visual_trace_labels.npz"
    for change in ({"two_demo": True}, {"input_ablation": "all_state"}):
        with pytest.raises(ValueError):
            iclr_training.command(argparse.Namespace(**{**vars(args), **change}), "match", Path("/view"))


def test_the_construction_swaps_the_class_only_inside_its_context() -> None:
    import icrt.util.model_constructor as constructor
    from iclr_optic.model import IclrTraceICRT, iclr_construction
    original = constructor.ICRT
    with iclr_construction(num_visual_trace_points=NUM_POINTS, loss_w_visual_trace=0.3, random_mask_visual_trace=True):
        assert constructor.ICRT.func is IclrTraceICRT and constructor.ICRT.keywords["loss_w_visual_trace"] == 0.3
    assert constructor.ICRT is original
