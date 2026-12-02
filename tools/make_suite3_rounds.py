#!/usr/bin/env python3
"""Make the Suite 3 data directories of a test round (python -m optic.evaluate --round K, K = 1 or 2).

The Suite 3 runner restores the plug start of a target from the dataset's meta/scenes.jsonl, so a new start_seed
reaches the scene only through that file. For round K this tool draws the plug start of every target of the round's
cases exactly as the dataset's starts were drawn (configure_episode(seed=start_seed), seeded disk sample, then the reset's
initialization record) and writes DATA/suite3_roundK.

The directory mirrors DATA/suite3 by symbolic links, except meta/scenes.jsonl, in which the rows of the
round's target episodes carry the new start_seed and plug start (start_source "seeded_disk_sample"; round0_start_seed
keeps the recorded seed). Before writing, the draw is checked on round 0: for every target it must reproduce the
recorded start exactly. Every drawn start is checked in the runner's own reset (not inserted before the first action).

Run it with the physics environment and LIBERO set up as for the evaluation (README); one subprocess per scene
variant.

Usage: python tools/make_suite3_rounds.py --data DATA --round K [--workers 3]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from optic import evaluate  # noqa: E402

def round_targets(round_: int) -> list[dict]:
    """One case per target episode of the round (all tests and levels), with its round-0 start seed."""
    zero, current = evaluate.cells(3, 0), evaluate.cells(3, round_)
    targets: dict[int, dict] = {}
    for key, cell in current.items():
        for line, line0 in zip(cell["lines"], zero[key]["lines"]):
            case, case0 = json.loads(line), json.loads(line0)
            if case["evaluation_job_id"] != case0["evaluation_job_id"]:
                raise ValueError("round cases are out of order")
            row = {k: case[k] for k in ("target_episode", "port_order", "target_lane", "start_seed", "scene_variant")}
            row["round0_start_seed"] = case0["start_seed"]
            seen = targets.setdefault(case["target_episode"], row)
            if seen != row:
                raise ValueError(f"target episode {case['target_episode']} has two starts in round {round_}")
    return sorted(targets.values(), key=lambda row: row["target_episode"])


def draw(data: Path, rows: list[dict], output: Path) -> None:
    """Child process: one scene variant. Draw round-0 and round-K starts and check them in the runner's reset."""
    from optic.libero import configure_libero_import, ensure_libero_config
    ensure_libero_config()
    from optic.suite3 import ood_variants, runner as se
    configure_libero_import()
    variants = {row["scene_variant"] for row in rows}
    if len(variants) != 1:
        raise ValueError(f"one scene variant per process, got {variants}")
    ood_variants.apply(variants.pop())
    scenes = {}
    for line in (data / "meta/scenes.jsonl").read_text().splitlines():
        if line.strip():
            scene = json.loads(line)
            scenes[scene["episode_index"]] = scene
    environment = se.Suite3Environment(max_native_steps=200)
    task = environment.env.env

    def initialization(row: dict, seed: int) -> dict:
        task.configure_episode(port_order=row["port_order"], target_lane=row["target_lane"], cable_lane=1, seed=seed)
        environment.env.reset()
        return json.loads(json.dumps(task.initialization_record))

    out = []
    try:
        for row in rows:
            recorded = scenes[row["target_episode"]]["initialization"]
            again = initialization(row, row["round0_start_seed"])
            if (again["connector_root_xyz"], again["yaw_radians"]) != (recorded["connector_root_xyz"],
                                                                       recorded["yaw_radians"]):
                raise ValueError(f"target {row['target_episode']}: the draw does not reproduce the recorded start")
            drawn = initialization(row, row["start_seed"])
            environment.reset(row, drawn)  # raises if the plug starts inserted
            out.append({**row, "connector_root_xyz": drawn["connector_root_xyz"], "yaw_radians": drawn["yaw_radians"]})
    finally:
        environment.close()
    output.write_text("".join(json.dumps(row) + "\n" for row in out))


def write_round(source: Path, target: Path, round_: int, poses: list[dict]) -> dict:
    if target.exists():
        raise SystemExit(f"{target} exists; remove it to make it again")
    by_episode = {row["target_episode"]: row for row in poses}
    target.mkdir(parents=True)
    for entry in sorted(source.iterdir()):
        if entry.name != "meta":
            os.symlink(entry.resolve(), target / entry.name)
    (target / "meta").mkdir()
    for entry in sorted((source / "meta").iterdir()):
        if entry.name != "scenes.jsonl":
            os.symlink(entry.resolve(), target / "meta" / entry.name)
    rows, changed = [], 0
    for line in (source / "meta/scenes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pose = by_episode.get(row["episode_index"])
        if pose is not None:
            if (row["port_order"], row["target_lane"], row["start_seed"]) != (
                    pose["port_order"], pose["target_lane"], pose["round0_start_seed"]):
                raise ValueError(f"episode {row['episode_index']}: the scene row and the case disagree")
            start = dict(row["initialization"], connector_root_xyz=pose["connector_root_xyz"],
                         yaw_radians=pose["yaw_radians"], start_source="seeded_disk_sample")
            row = dict(row, initialization=start, start_seed=pose["start_seed"], round=round_,
                       round0_start_seed=pose["round0_start_seed"])
            changed += 1
        rows.append(json.dumps(row))
    if changed != len(by_episode):
        raise ValueError(f"{len(by_episode) - changed} round targets have no row in {source}/meta/scenes.jsonl")
    (target / "meta/scenes.jsonl").write_text("\n".join(rows) + "\n")
    receipt = {"round": round_, "source": source.name, "targets": changed,
               "scenes_sha256": hashlib.sha256((target / "meta/scenes.jsonl").read_bytes()).hexdigest()}
    (target / "ROUND.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="data root holding suite3")
    p.add_argument("--round", type=int, choices=(1, 2), required=True)
    p.add_argument("--workers", type=int, default=3, help="scene variants drawn at the same time")
    p.add_argument("--draw", nargs=3, metavar=("DATA_DIR", "ROWS", "OUT"), help=argparse.SUPPRESS)
    a = p.parse_args()
    from optic.libero import ensure_libero_config
    ensure_libero_config()  # before the draws start: they import LIBERO in parallel
    if a.draw:
        draw(Path(a.draw[0]), [json.loads(line) for line in Path(a.draw[1]).read_text().splitlines() if line.strip()],
             Path(a.draw[2]))
        return
    with tempfile.TemporaryDirectory() as temporary:
        rows = round_targets(a.round)
        stems = []
        for variant in sorted({str(row["scene_variant"]) for row in rows}):
            part = [row for row in rows if str(row["scene_variant"]) == variant]
            stem = Path(temporary) / variant
            stem.with_suffix(".in.jsonl").write_text("".join(json.dumps(row) + "\n" for row in part))
            stems.append(stem)

        def run(stem):
            subprocess.run([sys.executable, __file__, "--round", str(a.round), "--data", str(a.data), "--draw",
                            str(a.data / "suite3"), str(stem.with_suffix(".in.jsonl")),
                            str(stem.with_suffix(".out.jsonl"))], check=True)

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(run, stems))
        poses = [json.loads(line) for stem in stems
                 for line in stem.with_suffix(".out.jsonl").read_text().splitlines() if line.strip()]
        receipt = write_round(a.data / "suite3", a.data / f"suite3_round{a.round}", a.round, poses)
        print(json.dumps({"directory": f"suite3_round{a.round}", **receipt}))


if __name__ == "__main__":
    main()
