#!/usr/bin/env python3
"""Render raw 3D data of OPTIC episodes by exact replay: per frame depth, segmentation and camera parameters.

Each episode is restored exactly and replayed with its recorded actions (src/optic/render3d.py). One file per
episode, frame-aligned with the episode's parquet: OUTPUT/chunk-XXX/episode_XXXXXX.npz; OUTPUT/summary.jsonl gets one
row per episode (frames, replay drift, seconds, bytes). Episodes already in summary.jsonl are skipped.

Cameras default to the suite's two dataset cameras, named like the parquet columns (image, wrist_image). --camera
adds a camera of the scene (NAME=MUJOCO_CAMERA, e.g. agentview=agentview or frontview=frontview); --look-at adds a
fixed camera to the scene (NAME=X,Y,Z:TX,TY,TZ, world frame, fovy 50) and renders it.

Usage: python tools/render_3d.py --suite N --data DATA/suiteN --output DIR [--episodes all|A:B|i,j,...]
           [--sim DIR] [--camera NAME=CAMERA ...] [--look-at NAME=X,Y,Z:TX,TY,TZ ...] [--rgb NAME ...]
           [--depth float16|float32|uint16_mm] [--all-geoms] [--shard K/N]
Needs MUJOCO_GL=egl (or osmesa) for offscreen rendering.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def select(spec: str, episodes: list[int]) -> list[int]:
    if spec == "all":
        return episodes
    if ":" in spec:
        lo, hi = (int(x) for x in spec.split(":"))
        return [e for e in episodes if lo <= e < hi]
    wanted = {int(x) for x in spec.split(",")}
    missing = wanted - set(episodes)
    if missing:
        raise SystemExit(f"No such episodes: {sorted(missing)}")
    return [e for e in episodes if e in wanted]


def look_at(spec: str) -> tuple[str, tuple]:
    name, value = spec.split("=", 1)
    position, target = (tuple(float(x) for x in part.split(",")) for part in value.split(":"))
    if len(position) != 3 or len(target) != 3:
        raise SystemExit(f"--look-at {spec}: expected NAME=X,Y,Z:TX,TY,TZ")
    return name, (position, target)


def render_many(options: dict, episodes: list[int]) -> None:
    """Render a list of episodes in this process (one Suite 3 scene variant per process)."""
    from optic import render3d
    replayer = render3d.Replayer(options["suite"], Path(options["data"]),
                                 sim=Path(options["sim"]) if options["sim"] else None)
    groups = render3d.ALL_GEOM_GROUPS if options["all_geoms"] else render3d.DATASET_GEOM_GROUPS
    output = Path(options["output"])
    try:
        for episode in episodes:
            start = time.monotonic()
            recorded = render3d.read_episode(replayer.data, episode)
            result = render3d.render_episode(replayer, episode, options["cameras"],
                                             extra_cameras=options["look_at"], rgb=options["rgb"],
                                             geom_groups=groups)
            path = render3d.episode_file(output, episode)
            size = render3d.save_episode(path, result, depth=options["depth"])
            drift = np.abs(result["state_replayed"] - recorded["state"])
            row = {"episode_index": episode, "file": str(path.relative_to(output)), "frames": len(drift),
                   "state_drift_max": float(drift.max()),
                   "eef_drift_max_mm": round(float(np.linalg.norm(drift[:, :3], axis=1).max()) * 1000, 3),
                   "seconds": round(time.monotonic() - start, 1), "bytes": size}
            with (output / "summary.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        replayer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--data", type=Path, required=True, help="the suite directory, e.g. DATA/suite1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", default="all", help="all, A:B (half-open range) or a comma list")
    parser.add_argument("--sim", type=Path, help="simulator files (default DATA/suiteN/sim)")
    parser.add_argument("--camera", action="append", default=[], metavar="NAME=CAMERA")
    parser.add_argument("--look-at", action="append", default=[], metavar="NAME=X,Y,Z:TX,TY,TZ")
    parser.add_argument("--rgb", action="append", default=[], metavar="NAME", help="also store a rendered RGB image")
    parser.add_argument("--depth", default="float16", choices=("float32", "float16", "uint16_mm"))
    parser.add_argument("--all-geoms", action="store_true",
                        help="also draw collision geoms (MuJoCo geom group 0), which the dataset images hide")
    parser.add_argument("--shard", default="0/1", help="K/N: render every N-th selected episode, starting at K")
    args = parser.parse_args()
    from optic import render3d
    rows = render3d.read_jsonl(args.data / "meta/scenes.jsonl")
    episodes = select(args.episodes, sorted(int(r["episode_index"]) for r in rows))
    k, n = (int(x) for x in args.shard.split("/"))
    episodes = episodes[k::n]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = args.output / "summary.jsonl"
    done = {json.loads(line)["episode_index"] for line in summary.read_text().splitlines() if line.strip()} \
        if summary.exists() else set()
    episodes = [e for e in episodes if e not in done]
    cameras = dict(render3d.DATASET_CAMERAS[args.suite])
    cameras.update(item.split("=", 1) for item in args.camera)
    extra = dict(look_at(spec) for spec in args.look_at)
    cameras.update({name: name for name in extra})
    options = {"suite": args.suite, "data": str(args.data), "sim": str(args.sim) if args.sim else None,
               "output": str(args.output), "cameras": cameras, "look_at": extra, "rgb": args.rgb,
               "depth": args.depth, "all_geoms": args.all_geoms}
    if args.suite != 3:
        render_many(options, episodes)
        return
    # A Suite 3 scene variant patches the scene module for the whole process: one child process per variant.
    import multiprocessing
    variants: dict[str, list[int]] = {}
    scene = {int(r["episode_index"]): r["scene_variant"] for r in rows}
    for episode in episodes:
        variants.setdefault(scene[episode], []).append(episode)
    context = multiprocessing.get_context("spawn")
    for variant, group in variants.items():
        process = context.Process(target=render_many, args=(options, group))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise SystemExit(f"Suite 3 {variant} episodes failed (exit code {process.exitcode})")


if __name__ == "__main__":
    main()
