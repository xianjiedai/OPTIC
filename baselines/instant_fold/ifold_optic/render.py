"""Instant-Fold's inputs of OPTIC episodes, rendered by exact replay: agentview RGB, depth and task-object mask.

Instant-Fold needs RGB-D and a foreground mask per frame; the OPTIC demonstrations were recorded with RGB only. Each
episode is restored exactly and replayed with its recorded actions (optic.render3d, the replay of the raw 3D data). At
the frames that Instant-Fold keeps (common.kept_frames_from_record on the recorded state and actions) it saves
mujoco.Renderer outputs of the `agentview` camera at 256x256 with mujoco.Renderer's default geom groups 0-2 (collision
geoms drawn, unlike the dataset images and the raw 3D data): RGB, depth (metres, float16, 0 off the mask) and the
task-object mask (geoms of top-level bodies other than the robot, its mount, the gripper, the table, the floor and the
world). At every frame it saves the grip-site world pose and the replayed 8-D state. Images are in the camera's own
orientation (not mirrored like the dataset images). The policy server gets the same images of the live simulator from
the evaluator (observation extras, policy_server.EXTRAS), so training, support and test inputs match.

Render with Mesa's software renderer (llvmpipe; see the README): another OpenGL implementation gives slightly
different edge pixels and depth.

Output per episode: OUT/episode_XXXXXX.npz with rgb (N,256,256,3) uint8, depth (N,256,256) float16, mask
(N,256,256) bool, frames (N,) kept frames, keyframes (frame indices), eef_T_world (T,4,4), state_replayed (T,8),
state_recorded (T,8), actions (T,7), cam_fovy, cam_pos (3), cam_mat (3,3) (MuJoCo cam_xpos / cam_xmat); one row per
episode in OUT/summary-K-of-N.jsonl. Episodes that have their file are skipped, so a run can be restarted.

Episodes (--episodes, comma list): train (split train of meta/scenes.jsonl: the training store), supports (the
supports of the suite's benchmark cases: the evaluation), all, a half-open range A:B or episode numbers.
A Suite 3 scene variant patches the scene module for the whole process, so Suite 3 renders each variant in its own
child process.

Usage: python -m ifold_optic.render --suite N --data DATA/suiteN --output RENDERS/suiteN
           [--episodes train,supports] [--sim DIR] [--shard K/N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from ifold_optic.common import CAMERA, kept_frames_from_record

REPOSITORY = Path(__file__).resolve().parents[3]
SITE = "gripper0_grip_site"
CASE_FILES = {1: ("cases.jsonl",), 2: ("cases.jsonl",), 3: ("cases.jsonl", "cases_l3.jsonl")}


def episode_file(root: Path, episode: int) -> Path:
    return Path(root) / f"episode_{int(episode):06d}.npz"


def object_geoms(geom_role: np.ndarray) -> np.ndarray:
    """Per geom id: True for the task objects (optic.render3d.geom_table role "object")."""
    return np.asarray(geom_role) == "object"


def to_instant_fold(result: dict, recorded: dict, frames: list[int], keyframes: list[int], eef: np.ndarray,
                    camera: dict) -> dict:
    """optic.render3d.render_episode output of the agentview camera -> the arrays of one rendered episode."""
    # render3d stores images mirrored like the dataset images; [:, :, ::-1] flips the width axis of every frame back
    rgb = np.ascontiguousarray(result[f"{CAMERA}_rgb"][:, :, ::-1])
    depth = np.ascontiguousarray(result[f"{CAMERA}_depth"][:, :, ::-1])
    segmentation = np.ascontiguousarray(result[f"{CAMERA}_segmentation"][:, :, ::-1])
    if not np.array_equal(result["frame_index"], frames):
        raise RuntimeError("rendered frames differ from the kept frames")
    is_object = object_geoms(result["geom_role"])
    mask = (segmentation >= 0) & is_object[np.clip(segmentation, 0, None)]
    return {"rgb": rgb, "depth": np.where(mask, depth, 0).astype(np.float16), "mask": mask,
            "frames": np.asarray(frames), "keyframes": np.asarray(keyframes), "eef_T_world": eef,
            "state_replayed": result["state_replayed"], "state_recorded": recorded["state"],
            "actions": recorded["actions"], "cam_fovy": camera["cam_fovy"], "cam_pos": camera["cam_pos"],
            "cam_mat": camera["cam_mat"]}


def render_one(replayer, episode: int) -> tuple[dict, dict]:
    import mujoco
    from optic import render3d
    recorded = render3d.read_episode(replayer.data, episode)
    frames, keyframes = kept_frames_from_record(recorded["state"], recorded["actions"])
    eef, camera = [], {}

    def on_frame(t: int, replay) -> None:
        model, data = replay.model, replay.data
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
        pose = np.eye(4)
        pose[:3, 3] = data.site_xpos[site]
        pose[:3, :3] = data.site_xmat[site].reshape(3, 3)
        eef.append(pose)
        if t == 0:
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
            camera.update(cam_fovy=float(model.cam_fovy[index]), cam_pos=data.cam_xpos[index].copy(),
                          cam_mat=data.cam_xmat[index].reshape(3, 3).copy())

    result = render3d.render_episode(replayer, episode, {CAMERA: CAMERA}, rgb=[CAMERA], frames=frames,
                                     geom_groups=render3d.ALL_GEOM_GROUPS, on_frame=on_frame)
    out = to_instant_fold(result, recorded, frames, keyframes, np.stack(eef), camera)
    drift = np.abs(out["state_replayed"] - out["state_recorded"])
    stats = {"frames": len(recorded["actions"]), "kept": len(frames), "keyframes": [int(k) for k in keyframes],
             "state_drift_max": float(drift.max()), "state_drift_pos_max_m": float(drift[:, :3].max()),
             "mask_pixels_frame0": int(out["mask"][0].sum())}
    return out, stats


def save(path: Path, arrays: dict) -> int:
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return path.stat().st_size


def render_many(suite: int, data: str, sim: str | None, output: str, episodes: list[int], summary: str) -> None:
    """Render a list of episodes in this process (Suite 3: of one scene variant)."""
    from optic import render3d
    replayer = render3d.Replayer(suite, Path(data), sim=Path(sim) if sim else None)
    try:
        for episode in episodes:
            path = episode_file(Path(output), episode)
            if path.exists():
                continue
            start = time.monotonic()
            arrays, stats = render_one(replayer, episode)
            row = {"episode_index": episode, "file": path.name, **stats, "bytes": save(path, arrays),
                   "seconds": round(time.monotonic() - start, 1)}
            with open(summary, "a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        replayer.close()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def support_episodes(suite: int, benchmarks: Path = REPOSITORY / "benchmarks") -> set[int]:
    """The support episodes of the suite's benchmark cases."""
    return {int(case["support_episode"]) for name in CASE_FILES[suite]
            for case in read_jsonl(Path(benchmarks) / f"suite{suite}" / name)}


def select(spec: str, scenes: list[dict], suite: int, benchmarks: Path = REPOSITORY / "benchmarks") -> list[int]:
    episodes = sorted(int(row["episode_index"]) for row in scenes)
    chosen: set[int] = set()
    for item in spec.split(","):
        if item == "all":
            chosen |= set(episodes)
        elif item == "train":
            chosen |= {int(row["episode_index"]) for row in scenes if row["split"] == "train"}
        elif item == "supports":
            chosen |= support_episodes(suite, benchmarks)
        elif ":" in item:
            lo, hi = (int(x) for x in item.split(":"))
            chosen |= {e for e in episodes if lo <= e < hi}
        else:
            chosen.add(int(item))
    missing = chosen - set(episodes)
    if missing:
        raise SystemExit(f"Suite {suite} has no episodes {sorted(missing)[:10]}")
    return sorted(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--data", type=Path, required=True, help="the suite directory, e.g. DATA/suite1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", default="train,supports",
                        help="comma list of train, supports, all, A:B (half-open) or episode numbers")
    parser.add_argument("--sim", type=Path, help="simulator files (default DATA/suiteN/sim)")
    parser.add_argument("--shard", default="0/1", help="K/N: render every N-th selected episode, starting at K")
    args = parser.parse_args()
    scenes = read_jsonl(args.data / "meta/scenes.jsonl")
    k, n = (int(x) for x in args.shard.split("/"))
    episodes = [e for e in select(args.episodes, scenes, args.suite)[k::n] if not episode_file(args.output, e).exists()]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = str(args.output / f"summary-{k}-of-{n}.jsonl")
    common = (args.suite, str(args.data), str(args.sim) if args.sim else None, str(args.output))
    if args.suite != 3:
        render_many(*common, episodes, summary)
        return
    import multiprocessing
    variant = {int(row["episode_index"]): row["scene_variant"] for row in scenes}
    groups: dict[str, list[int]] = {}
    for episode in episodes:
        groups.setdefault(variant[episode], []).append(episode)
    context = multiprocessing.get_context("spawn")
    for name, group in sorted(groups.items()):
        process = context.Process(target=render_many, args=(*common, group, summary))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise SystemExit(f"Suite 3 {name} episodes failed (exit code {process.exitcode})")


if __name__ == "__main__":
    main()
