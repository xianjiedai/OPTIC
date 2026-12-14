"""Rendered training episodes (ifold_optic.render) -> Instant-Fold training store, training pairs and normalizers.

Output root:
  episodes/ep<index>.h5   rgb, depth, mask, states (N, 10), frames, keyframes (indices into the N kept frames), K
                          (layout in ifold_optic/dataset.py; images lzf-compressed, one chunk per frame)
  episodes.json           [{episode_index, frames, kept, keyframes}]
  pairs.json              the suite's training pairs per rule, benchmarks/suiteN/training_pairs.json (checked against
                          SUITES[suite]["pairs_sha256"])
  norm_stats.json         upstream calibrate_action_normalizers over all training episodes: symmetric bounds (x1.05) of
                          the per-step xyz deltas (traj_min/max) and of the deltas to the next keyframe (keypose_min/max)
  receipt.json

The training episodes are the episodes with split "train" in meta/scenes.jsonl, the first episodes of the suite.

Usage: python -m ifold_optic.convert --suite {1,2,3} --renders RENDERS/suiteN --output STORE/suiteN [--workers N]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from ifold_optic.common import IMAGE_SIZE, NHIST, closed_from_actions, cv_from_world, intrinsics, state_vectors

REPOSITORY = Path(__file__).resolve().parents[3]
# pairs_sha256: pairs_digest() of the suite's training pairs (the "conditions" block of the training pairs file)
SUITES = {
    1: {"train_episodes": 2015, "pairs": "benchmarks/suite1/training_pairs.json",
        "pairs_sha256": "fb5fdd454852fd68aa62e29b678dd8de030765b03be7f1d228aab57319799a65"},
    2: {"train_episodes": 1920, "pairs": "benchmarks/suite2/training_pairs.json",
        "pairs_sha256": "e2f7ec5c309faf1147ec0f8c2fe8e45aa8e1e6c3c1ba275cdd77495b4ca2d4cd"},
    3: {"train_episodes": 1080, "pairs": "benchmarks/suite3/training_pairs.json",
        "pairs_sha256": "ea18bba2f05fa8d2c176f7c5ce900171fa5ffa94c862cd00b5562de8a1580a52"},
}
CONDITIONS = ("match", "object", "location")


def pairs_digest(document: dict) -> str:
    """sha256 of a training pairs file's pairs (its "conditions" block, canonical JSON)."""
    canonical = json.dumps(document["conditions"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def episode_arrays(z) -> dict:
    """npz from ifold_optic.render -> the arrays of one training episode."""
    frames = np.asarray(z["frames"])
    T_cv_w = cv_from_world(z["cam_pos"], z["cam_mat"])
    closed = closed_from_actions(z["actions"])
    states = state_vectors(z["eef_T_world"][frames], closed[frames], T_cv_w)
    position = {int(f): i for i, f in enumerate(frames)}
    keyframes = np.asarray([position[int(k)] for k in z["keyframes"]], dtype=np.int64)
    return {"rgb": z["rgb"], "depth": z["depth"], "mask": z["mask"], "states": states, "frames": frames,
            "keyframes": keyframes, "K": intrinsics(float(z["cam_fovy"]))}


def deltas(states: np.ndarray, keyframes: np.ndarray):
    traj = states[1:, :3] - states[:-1, :3]
    t = np.arange(NHIST, max(NHIST, len(states) - 2) + 1)
    nxt = np.clip(np.searchsorted(keyframes, t, side="right"), 0, len(keyframes) - 1)
    return traj, states[keyframes[nxt], :3] - states[t, :3]


def _convert_one(task: tuple[str, str]) -> dict:
    import h5py
    src, out = task
    with np.load(src) as z:
        e = episode_arrays(z)
        drift = float(np.abs(z["state_replayed"] - z["state_recorded"])[:, :3].max())
        T = len(z["actions"])
    tmp = Path(out).with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs["source_npz"] = Path(src).name
        f.create_dataset("rgb", data=e["rgb"], chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 3), compression="lzf")
        f.create_dataset("depth", data=e["depth"], chunks=(1, IMAGE_SIZE, IMAGE_SIZE), compression="lzf")
        f.create_dataset("mask", data=e["mask"], chunks=(1, IMAGE_SIZE, IMAGE_SIZE), compression="lzf")
        for key in ("states", "frames", "keyframes", "K"):
            f.create_dataset(key, data=e[key])
    tmp.replace(out)
    traj, kp = deltas(e["states"], e["keyframes"])
    return {"frames": T, "kept": len(e["states"]), "keyframes": e["keyframes"].tolist(), "drift_pos_max_m": drift,
            "traj_absmax": np.abs(traj).max(0).tolist(), "kp_absmax": np.abs(kp).max(0).tolist(),
            "mask_empty_frames": int((e["mask"].reshape(len(e["mask"]), -1).sum(1) == 0).sum())}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def convert(suite: int, renders: Path, output: Path, workers: int, repository: Path = REPOSITORY,
            data: Path | None = None, allow_partial: bool = False) -> None:
    spec = SUITES[suite]
    document = json.loads((Path(repository) / spec["pairs"]).read_text())
    if pairs_digest(document) != spec["pairs_sha256"]:
        raise ValueError(f"{spec['pairs']} differs from the training pairs of the benchmark")
    if data is not None:  # the training episodes are the first episodes of the suite
        train = sorted(int(r["episode_index"]) for r in read_jsonl(Path(data) / "meta/scenes.jsonl")
                       if r["split"] == "train")
        if train != list(range(spec["train_episodes"])):
            raise ValueError(f"{data}: the training episodes are not episodes 0-{spec['train_episodes'] - 1}")
    files = {int(p.stem.split("_")[1]): p for p in Path(renders).glob("episode_*.npz")}
    indices = sorted(i for i in files if i < spec["train_episodes"])
    if not allow_partial and indices != list(range(spec["train_episodes"])):
        raise ValueError(f"{len(indices)} rendered training episodes, expected {spec['train_episodes']}")
    (output / "episodes").mkdir(parents=True)
    t0 = time.time()
    tasks = [(str(files[i]), str(output / "episodes" / f"ep{i:06d}.h5")) for i in indices]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_convert_one, tasks, chunksize=2))
    index_rows = [{"episode_index": i, **{k: r[k] for k in ("frames", "kept", "keyframes")}} for i, r in zip(indices, rows)]
    (output / "episodes.json").write_text(json.dumps(index_rows) + "\n")
    traj = np.max([r["traj_absmax"] for r in rows], 0) * 1.05
    kp = np.max([r["kp_absmax"] for r in rows], 0) * 1.05
    norm = {"traj_min": (-traj).tolist(), "traj_max": traj.tolist(), "keypose_min": (-kp).tolist(),
            "keypose_max": kp.tolist(), "rule": "upstream calibrate_action_normalizers (relative, keypose), x1.05"}
    (output / "norm_stats.json").write_text(json.dumps(norm, indent=2) + "\n")
    present = set(indices)
    pairs = {}
    for condition in CONDITIONS:
        table = {}
        for entry in document["conditions"][condition]:
            target, bank = entry["target_episode"], entry["supports"]
            if target in bank:
                raise ValueError(f"{condition}: target {target} is its own support")
            if target in present and all(s in present for s in bank):
                table[str(target)] = list(bank)
        pairs[condition] = table
    (output / "pairs.json").write_text(json.dumps({
        "rule": "pass p prompts target t with supports[t][p % K]; episode indices of the suite", "suite": suite,
        "conditions": pairs}) + "\n")
    kept = np.array([r["kept"] for r in rows]); nkf = np.array([len(r["keyframes"]) for r in rows])
    receipt = {"suite": suite, "renders": str(Path(renders).resolve()), "pairs": spec["pairs"],
               "pairs_sha256": spec["pairs_sha256"], "episodes": len(rows),
               "frames": int(sum(r["frames"] for r in rows)), "kept_frames": int(kept.sum()),
               "mean_kept": float(kept.mean()),
               "keyframe_count_histogram": {int(k): int((nkf == k).sum()) for k in np.unique(nkf)},
               "replay_drift_pos_max_m": max(r["drift_pos_max_m"] for r in rows),
               "frames_with_empty_mask": int(sum(r["mask_empty_frames"] for r in rows)),
               "paired_targets": {c: len(pairs[c]) for c in CONDITIONS}, "norm_stats": norm,
               "seconds": round(time.time() - t0, 1)}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--renders", type=Path, required=True, help="the suite's ifold_optic.render output")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, help="the suite directory (DATA/suiteN): checks the training episodes")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.output.exists():
        p.error(f"{a.output} exists; convert into a new directory")
    try:
        convert(a.suite, a.renders, a.output, a.workers, data=a.data)
    except BaseException:
        if a.output.exists() and not (a.output / "receipt.json").exists():
            shutil.rmtree(a.output)
        raise


if __name__ == "__main__":
    main()
