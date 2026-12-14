"""Convert the training episodes of an OPTIC suite into BPP's zarr replay buffer, plus the suite's training pairs.

The replay buffer holds one task per episode (task name = episode name = "ep<index>"), so BPP's task sampling
never pairs two episodes by itself: every prompt comes from pairs.json, which maps each training target to the
supports of the suite's training pairs, benchmarks/suiteN/training_pairs.json (the pairs every model of the
benchmark trains on; their content is checked against SUITES[suite]["pairs_sha256"]). Pass p prompts a target with
supports[p % K]; the trainer picks p = epoch. The training episodes are the episodes with split "train" in the
suite's meta/scenes.jsonl, the first episodes of the dataset.

Usage: python -m bpp_optic.convert --suite {1,2,3} --data DATA --output DIR [--optic DIR] [--episodes A:B] [--workers N]
  --data     the OPTIC data root (contains suiteN/, a LeRobot v2.1 dataset with data/ and meta/)
  --optic    the OPTIC repository with benchmarks/ (default: the repository that holds this baseline)
  --episodes restrict to training episodes A..B-1 (smoke tests); pairs are kept only when the target and all of its
             supports are inside the range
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

from bpp_optic.common import BPP_ACTION_DIM, CAMERAS, IMAGE_SIZE, read_episode

REPOSITORY = Path(__file__).resolve().parents[3]  # the OPTIC repository that holds this baseline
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
LOWDIM_SHAPES = {"ee_pos": 3, "ee_ori": 6, "gripper_states": 2, "action": BPP_ACTION_DIM}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def pairs_digest(document: dict) -> str:
    """sha256 of a training pairs file's pairs (its "conditions" block, canonical JSON), independent of its
    descriptive fields."""
    canonical = json.dumps(document["conditions"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_episodes(suite: int, data: Path) -> list[tuple[int, Path]]:
    """(episode index, parquet) of the suite's training episodes: split "train" in DATA/suiteN/meta/scenes.jsonl, at
    the episode paths of the LeRobot metadata (meta/info.json)."""
    spec, directory = SUITES[suite], Path(data) / f"suite{suite}"
    info = json.loads((directory / "meta/info.json").read_text())
    rows = [row for row in read_jsonl(directory / "meta/scenes.jsonl") if row["split"] == "train"]
    result = []
    for row in sorted(rows, key=lambda r: r["episode_index"]):
        index = int(row["episode_index"])
        path = directory / info["data_path"].format(episode_chunk=index // int(info["chunks_size"]),
                                                    episode_index=index)
        if not path.is_file():
            raise FileNotFoundError(f"Episode {index}: {path} does not exist")
        result.append((index, path))
    if [index for index, _ in result] != list(range(spec["train_episodes"])):
        raise ValueError(f"Suite {suite}: the training episodes must be episodes 0..{spec['train_episodes'] - 1}")
    return result


def pairs_document(suite: int, document: dict, task_of: dict[int, int], complete: bool) -> dict:
    """pairs.json: for every rule, replay-buffer task -> its supports' tasks, from the suite's training pairs. A
    complete conversion pairs every training episode; a partial one keeps the targets whose supports it holds."""
    pairs = {}
    for condition in CONDITIONS:
        rows = {}
        for entry in document["conditions"][condition]:
            target, bank = entry["target_episode"], entry["supports"]
            if target in bank:
                raise ValueError(f"{condition}: target {target} is its own support")
            if target in task_of and all(s in task_of for s in bank):
                rows[str(task_of[target])] = [task_of[s] for s in bank]
        if complete and len(rows) != len(task_of):
            raise ValueError(f"{condition}: {len(rows)} paired targets, expected every training episode")
        pairs[condition] = rows
    return {"rule": "pass p prompts task t with supports[t][p % K]; keys and values are replay-buffer task indices",
            "suite": suite, "conditions": pairs}


def _write_images(task: tuple[str, int, str]) -> int:
    import zarr
    zarr_path, start, parquet = task
    root = zarr.open(zarr_path, mode="r+")
    episode = read_episode(parquet, columns=tuple(optic for _, optic in CAMERAS))
    for key, _ in CAMERAS:
        root["data"][key][start:start + len(episode[key])] = episode[key]
    return len(episode[CAMERAS[0][0]])


def convert(suite: int, data: Path, optic: Path, output: Path, episodes: tuple[int, int] | None,
            workers: int) -> None:
    import zarr
    from numcodecs import Blosc
    spec = SUITES[suite]
    supports_path = optic / spec["pairs"]
    document = json.loads(supports_path.read_text())
    if pairs_digest(document) != spec["pairs_sha256"]:
        raise ValueError(f"The pairs of {supports_path} differ from the benchmark's training pairs")
    selected = train_episodes(suite, data)
    if episodes is not None:
        selected = [item for item in selected if episodes[0] <= item[0] < episodes[1]]
    output.mkdir(parents=True)
    zarr_path = output / "replay.zarr"
    started = time.time()

    lowdim = {key: [] for key in LOWDIM_SHAPES}
    lengths = []
    for index, path in selected:
        episode = read_episode(path, columns=("state", "actions"))
        for key in LOWDIM_SHAPES:
            lowdim[key].append(episode[key])
        lengths.append(len(episode["action"]))
    ends = np.cumsum(lengths).astype(np.int64)
    names = np.array([f"ep{index:06d}" for index, _ in selected])
    total = int(ends[-1])

    root = zarr.group(zarr.DirectoryStore(str(zarr_path)))
    data_group, meta = root.require_group("data"), root.require_group("meta")
    root.require_group("labels")
    for key in ("episode_ends", "task_data_ends", "task_labels_ends"):
        meta.array(key, ends, dtype=np.int64, compressor=None)
    meta.array("task_lengths", np.asarray(lengths, dtype=np.int64), dtype=np.int64, compressor=None)
    meta.array("episode_names", names, dtype=str, compressor=None)
    meta.array("task_names", names, dtype=str, compressor=None)
    meta.array("source_episode_index", np.array([index for index, _ in selected], dtype=np.int64),
               compressor=None)
    for key, width in LOWDIM_SHAPES.items():
        values = np.concatenate(lowdim[key]).astype(np.float32)
        assert values.shape == (total, width)
        data_group.array(key, values, chunks=(min(total, 100_000), width), compressor=None)
    for key, _ in CAMERAS:
        data_group.zeros(key, shape=(total, IMAGE_SIZE, IMAGE_SIZE, 3), chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 3),
                         dtype=np.uint8, compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE))
    starts = np.concatenate([[0], ends[:-1]])
    tasks = [(str(zarr_path), int(start), str(path)) for start, (_, path) in zip(starts, selected)]
    written = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, length in enumerate(pool.map(_write_images, tasks, chunksize=4), 1):
            written += length
            if count % 200 == 0 or count == len(tasks):
                print(f"images: {count}/{len(tasks)} episodes, {written}/{total} frames, "
                      f"{time.time() - started:.0f}s", flush=True)
    if written != total:
        raise RuntimeError(f"Wrote {written} image frames, expected {total}")

    task_of = {index: task for task, (index, _) in enumerate(selected)}
    document = pairs_document(suite, document, task_of, complete=episodes is None)
    pairs = document["conditions"]
    (output / "pairs.json").write_text(json.dumps(document) + "\n")
    receipt = {"suite": suite, "data": str((data / f"suite{suite}").resolve()), "training_pairs": spec["pairs"],
               "training_pairs_sha256": sha256_file(supports_path), "pairs_sha256": spec["pairs_sha256"],
               "episodes": len(selected),
               "first_episode": selected[0][0], "last_episode": selected[-1][0], "frames": total,
               "paired_targets": {c: len(pairs[c]) for c in CONDITIONS},
               "max_length": int(max(lengths)), "mean_length": float(np.mean(lengths)),
               "image_size": IMAGE_SIZE, "seconds": round(time.time() - started, 1)}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--data", type=Path, required=True, help="OPTIC data root (contains suiteN/)")
    parser.add_argument("--optic", type=Path, default=REPOSITORY, help="OPTIC repository (default: the enclosing one)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", help="A:B, a range of training episodes for smoke tests")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    episodes = tuple(int(v) for v in args.episodes.split(":")) if args.episodes else None
    if args.output.exists():
        parser.error(f"{args.output} exists; convert into a new directory")
    try:
        convert(args.suite, args.data, args.optic, args.output, episodes, args.workers)
    except BaseException:
        if args.output.exists() and not (args.output / "receipt.json").exists():
            shutil.rmtree(args.output)
        raise


if __name__ == "__main__":
    main()
