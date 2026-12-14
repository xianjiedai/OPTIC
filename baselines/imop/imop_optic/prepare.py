"""Prepare IMOP's training of one suite: the invariant-region labels of the training episodes and the training pairs.

Reads the IMOP clouds of the suite's training episodes (DATA/baselines/imop/suiteN, tools/download_data.py --imop;
split "train" in DATA/suiteN/meta/scenes.jsonl) and benchmarks/suiteN/training_pairs.json (checked against the
digests below) and writes into OUTPUT:
  episodes.json   [{episode_index, frames, key_ids, grasped, receiver}]: keyframes and the invariant-region label of
                  every keyframe (common.key_instances)
  pairs.json      the training pairs per rule, {"conditions": {rule: {target: [supports]}}}, in the file's order
  receipt.json    counts and checks
The clouds themselves are read in place by the training (dataset.KeyframeDB).

Usage: python -m imop_optic.prepare --suite {1,2,3} --data DATA --output runs/imop/data/suiteN [--workers 16]
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("match", "object", "location")
# pairs_sha256: sha256 of the canonical JSON of the "conditions" block of benchmarks/suiteN/training_pairs.json
SUITES = {
    1: {"train_episodes": 2015, "keyframes": 5,
        "pairs_sha256": "fb5fdd454852fd68aa62e29b678dd8de030765b03be7f1d228aab57319799a65"},
    2: {"train_episodes": 1920, "keyframes": 6,
        "pairs_sha256": "e2f7ec5c309faf1147ec0f8c2fe8e45aa8e1e6c3c1ba275cdd77495b4ca2d4cd"},
    3: {"train_episodes": 1080, "keyframes": 7,
        "pairs_sha256": "ea18bba2f05fa8d2c176f7c5ce900171fa5ffa94c862cd00b5562de8a1580a52"},
}


def pairs_digest(document: dict) -> str:
    canonical = json.dumps(document["conditions"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def train_episodes(suite: int, data: Path) -> list[int]:
    rows = [json.loads(line) for line in (Path(data) / f"suite{suite}/meta/scenes.jsonl").read_text().splitlines()
            if line.strip()]
    return sorted(int(row["episode_index"]) for row in rows if row["split"] == "train")


def label_episode(path: str) -> dict:
    """Keyframes and invariant-region labels of one training episode's clouds."""
    from imop_optic.common import key_instances
    with np.load(path, allow_pickle=False) as z:
        frames, offsets, mask, pcd = z["frames"], z["offsets"], z["mask"], z["pcd"]
        eef = z["eef_T_world"][frames]
        names = [str(n) for n in z["names"]]
        open_ = z["open"]
    labels = [mask[offsets[i]:offsets[i + 1]].astype(np.int64) for i in range(len(frames))]
    points = [pcd[offsets[i]:offsets[i + 1]] for i in range(len(frames))]
    key, diag = key_instances(labels, points, eef, open_, names)
    return {"frames": [int(f) for f in frames], "key_ids": key, **diag}


def prepare(suite: int, data: Path, clouds: Path, output: Path, workers: int) -> dict:
    spec = SUITES[suite]
    pairs_file = ROOT / f"benchmarks/suite{suite}/training_pairs.json"
    document = json.loads(pairs_file.read_text())
    if pairs_digest(document) != spec["pairs_sha256"]:
        raise ValueError(f"{pairs_file} differs from the benchmark's training pairs")
    episodes = train_episodes(suite, data)
    if episodes != list(range(spec["train_episodes"])):
        raise ValueError(f"suite {suite}: {len(episodes)} training episodes, expected 0..{spec['train_episodes'] - 1}")
    files = [clouds / f"episode_{e:06d}.npz" for e in episodes]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} cloud files missing, e.g. {missing[0]} (tools/download_data.py --imop)")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(label_episode, map(str, files), chunksize=8))
    counts = Counter(len(r["frames"]) for r in rows)
    if set(counts) != {spec["keyframes"]}:
        raise ValueError(f"keyframe counts {dict(counts)}, expected {spec['keyframes']} per episode")
    present = set(episodes)
    pairs = {}
    for condition in CONDITIONS:
        table = {}
        for entry in document["conditions"][condition]:
            target, bank = int(entry["target_episode"]), [int(s) for s in entry["supports"]]
            if target in bank:
                raise ValueError(f"{condition}: target {target} is its own support")
            if target not in present or not all(s in present for s in bank):
                raise ValueError(f"{condition}: pair of target {target} outside the training episodes")
            table[str(target)] = bank
        pairs[condition] = table
    output.mkdir(parents=True)
    (output / "episodes.json").write_text(json.dumps(
        [{"episode_index": e, "frames": r["frames"], "key_ids": r["key_ids"], "grasped": r["grasped"],
          "receiver": r["receiver"]} for e, r in zip(episodes, rows)]) + "\n")
    (output / "pairs.json").write_text(json.dumps({"suite": suite, "conditions": pairs}) + "\n")
    from imop_optic.dataset import build_pairs
    _, pair_stats = build_pairs(output, list(CONDITIONS))
    strip = lambda n: n.split("_port_")[0] + "_port" if "_port_" in n else n  # noqa: E731
    receipt = {"suite": suite, "clouds": str(clouds.resolve()), "training_pairs": str(pairs_file.relative_to(ROOT)),
               "pairs_sha256": spec["pairs_sha256"], "episodes": len(rows),
               "keyframes_per_episode": spec["keyframes"], "pairs": pair_stats,
               "grasped": Counter(r["grasped"] for r in rows).most_common(12),
               "receiver_kind": Counter(strip(r["receiver"]) for r in rows).most_common(12),
               "grasp_dist_m_max": max(r["grasp_dist_m"] for r in rows),
               "receiver_dist_m_max": max(r["receiver_dist_m"] for r in rows),
               "seconds": round(time.time() - t0, 1)}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--data", type=Path, required=True, help="the OPTIC data directory (DATA)")
    p.add_argument("--clouds", type=Path, help="default: DATA/baselines/imop/suiteN")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.output.exists():
        p.error(f"{a.output} exists; prepare into a new directory")
    clouds = a.clouds or a.data / f"baselines/imop/suite{a.suite}"
    print(json.dumps(prepare(a.suite, a.data, clouds, a.output, a.workers), indent=2), flush=True)


if __name__ == "__main__":
    main()
