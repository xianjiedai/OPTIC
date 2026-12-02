"""Audit, preflight or train the ICLR baseline with the ICRT recipe on OPTIC Suite 1, 2 or 3.

Exactly icrt_optic.training (same pairs, passes, batch, learning rate, seed, random transformer, frozen CrossMAE,
16-step supervision) plus ICLR's visual trace: after the training view is built, every Train episode gets its
5-point gripper trace labels (iclr_optic.visual_trace) in OUTPUT/training_view/visual_trace_labels.npz, and the
trainer runs with --visual-trace-labels. The camera of each suite is the fixed policy ('image') camera of the suite's
simulator, stored in iclr_optic/config/camera_suite<N>.json.
Usage: same arguments as python -m icrt_optic.training (see its help) for the models match, object, location and
unified (not --two-demo or --input-ablation), plus --smoke-updates N, which turns the two-update preflight into an
N-update engineering smoke run (never a benchmark checkpoint). --seed N replaces the recipe seed exactly as for
ICRT, so ICRT and ICLR of one seed share the target order.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from icrt_optic import training as icrt_training
from iclr_optic.visual_trace import OPTIC_CONVENTION, IMAGE_SIZE, NUM_POINTS, episode_labels

PACKAGE = Path(__file__).resolve().parent
# The trainer subprocess imports iclr_optic (model and labels): put baselines/iclr on its path.
icrt_training.EXTRA_PYTHONPATH.append(str(PACKAGE.parent))
LABELS = "visual_trace_labels.npz"
_build_view, _command = icrt_training.build_training_view, icrt_training.command


def camera(suite_id: int) -> dict:
    return json.loads((PACKAGE / f"config/camera_suite{suite_id}.json").read_text())


def write_labels(suite_id: int, view: Path) -> Path:
    import pyarrow.parquet as pq
    suite = icrt_training.read_recipe()["suites"][str(suite_id)]
    root = view / suite["dataset"]
    info = json.loads((root / "meta/info.json").read_text())
    chunk_size = int(info.get("chunks_size", 1000))
    lens = camera(suite_id)
    meta = {"schema": "iclr_optic_visual_trace_v1", "dataset": suite["dataset"], "points": NUM_POINTS,
            "image_size": IMAGE_SIZE, "convention": OPTIC_CONVENTION, "camera": lens,
            "label": "per step t: eef pixels at linspace(t, T-1, 5) of the episode, divided by the image size",
            "source": "ICLR 1f0f7c7 visual_trace_process_libero.py + make_visual_trace"}
    arrays = {}
    for episode in range(suite["train_episodes"]):
        path = root / info["data_path"].format(episode_chunk=episode // chunk_size, episode_index=episode)
        state = np.asarray(pq.read_table(path, columns=["state"]).column("state").to_pylist(), dtype=np.float64)
        arrays[f"e{episode}"] = episode_labels(state, lens)
    values = np.concatenate(list(arrays.values()))
    meta["label_range"] = {"min": values.min(axis=0).round(4).tolist(), "max": values.max(axis=0).round(4).tolist()}
    meta["outside_image_fraction"] = float(((values < 0) | (values > 1)).mean())
    target = view / LABELS
    np.savez(target, meta=np.asarray(json.dumps(meta)), **arrays)
    return target


def build_training_view(suite_id, data, optic, view, passes, two_demo=False):
    if two_demo:
        raise ValueError("The ICLR baseline trains the models match, object, location and unified only")
    result = _build_view(suite_id, data, optic, view, passes)
    labels = write_labels(suite_id, view)
    receipt = json.loads((view / "data_receipt.json").read_text())
    receipt["visual_trace_labels_sha256"] = icrt_training.sha256_file(labels)
    (view / "data_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return result


SMOKE_UPDATES = None


def command(args, model, view):
    if args.two_demo or args.input_ablation != "none":
        raise ValueError("The ICLR baseline trains the models match, object, location and unified only")
    result = [*_command(args, model, view), "--visual-trace-labels", str(view / LABELS)]
    if SMOKE_UPDATES is not None:
        if args.phase != "preflight":
            raise ValueError("--smoke-updates only extends the preflight phase")
        result[result.index("--max-updates") + 1] = str(SMOKE_UPDATES)
    return result


def main():
    global SMOKE_UPDATES
    if "--smoke-updates" in sys.argv:
        index = sys.argv.index("--smoke-updates")
        SMOKE_UPDATES = int(sys.argv[index + 1])
        del sys.argv[index:index + 2]
    icrt_training.build_training_view = build_training_view
    icrt_training.command = command
    icrt_training.main()


if __name__ == "__main__":
    main()
