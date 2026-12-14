"""Training data of IMOP on OPTIC: the keyframe clouds with the interface of IMOP's RLBenchDataset, and the pairs.

Clouds: DATA/baselines/imop/suiteN/episode_XXXXXX.npz (tools/download_data.py --imop), one file per episode:
  pcd (P,3) rgb (P,3) normal (P,3) mask (P,) concatenated over keyframes, offsets (K+1,), frames (K,), poses (K,7)
  pose7 of the grip site, open (K,), pose0 (7,), names (instance names, label k -> names[k-1]), eef_T_world (T,4,4)
Prepared (imop_optic.prepare): episodes.json (frames and invariant-region labels key_ids per training episode),
pairs.json (the training pairs per rule), receipt.json.

KeyframeDB.get(task, e, kf) returns what IMOP's RLBenchDataset.get(task, e, kf) returns for a keyframe (frame kf), so
IMOP's RLBenchTransitionPairDataset and RLBenchCollator are used unchanged; `task` is the pairing rule.

Pairs: IMOP samples two demonstrations of one task with the same number of keyframes and pairs their keyframes by
position (tau_i and tau_j with |tau_i| = |tau_j|). Here the demonstrations of a pair are a training target and one of
its supports in benchmarks/suiteN/training_pairs.json; every episode of a suite has the same number of keyframes, so
every pair is used.
"""
from __future__ import annotations

import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from imop_optic.common import frame_item

CONDITIONS = ("match", "object", "location")
STORE_KEYS = ("pcd", "rgb", "normal", "mask", "offsets", "frames", "poses", "open", "pose0", "names")


def cloud_path(clouds: Path, episode: int) -> Path:
    return Path(clouds) / f"episode_{int(episode):06d}.npz"


class KeyframeDB:
    """Duck-types IMOP's RLBenchDataset for the methods its pair dataset uses (tasks, get, get_kfs, get_next_kf).
    key_ids: {episode: invariant-region label per keyframe} (training); without them every label is -1 (a support:
    the invariant-region network finds the region)."""

    def __init__(self, clouds: Path | None, tasks: list[str], key_ids: dict[int, list[int]] | None = None,
                 cache: int = 4096, files: dict | None = None):
        self.clouds = Path(clouds) if clouds is not None else None
        self.tasks = list(tasks)
        self.key_ids = key_ids or {}
        self.files = files or {}
        self._load = lru_cache(maxsize=cache)(self._load_uncached)

    def path(self, e: int) -> Path:
        if e in self.files:
            return Path(self.files[e])
        return cloud_path(self.clouds, e)

    def _load_uncached(self, e: int) -> dict:
        with np.load(self.path(e), allow_pickle=False) as z:
            d = {k: z[k] for k in STORE_KEYS}
        d["names"] = [str(n) for n in d["names"]]
        d["key_ids"] = np.asarray(self.key_ids[e]) if e in self.key_ids else np.full(len(d["frames"]), -1)
        d["frame_pos"] = {int(f): i for i, f in enumerate(d["frames"])}
        return d

    def get_kfs(self, task, e, exclude_last=True) -> list[int]:
        frames = [int(f) for f in self._load(int(e))["frames"]]
        return frames[:-1] if exclude_last else frames

    def get_next_kf(self, task, e, kf) -> int:
        frames = self.get_kfs(task, e, exclude_last=False)
        later = [k for k in frames if k > kf]
        return later[0] if later else kf

    def cloud(self, e: int, i: int) -> dict:
        d = self._load(int(e))
        s, t = int(d["offsets"][i]), int(d["offsets"][i + 1])
        return {"pcd": d["pcd"][s:t], "rgb": d["rgb"][s:t], "normal": d["normal"][s:t],
                "mask": d["mask"][s:t].astype(np.int64)}

    def get(self, task, e, kf, training=True, **_) -> dict:
        d = self._load(int(e))
        i = d["frame_pos"][int(kf)]
        j = min(i + 1, len(d["frames"]) - 1)
        names = {k + 1: n for k, n in enumerate(d["names"])}
        names[0] = "background"
        key = int(d["key_ids"][i])
        item = frame_item(self.cloud(e, i), d["poses"][i], d["pose0"], d["open"][i], names,
                          next_={"pose": d["poses"][j], "open": d["open"][j]},
                          task=task, e=int(e), kf_t=int(kf), **{"kf_t+1": int(d["frames"][j])})
        item.update(key_id=key, key_ids=[key], key_name=names.get(key, ""), key_names=[names.get(key, "")],
                    grasp_id=-1, grasp_name="")
        return item


def read_prepared(prepared: Path) -> tuple[dict, dict]:
    """({episode: row of episodes.json}, pairs.json conditions) of an imop_optic.prepare output."""
    prepared = Path(prepared)
    index = {int(r["episode_index"]): r for r in json.loads((prepared / "episodes.json").read_text())}
    return index, json.loads((prepared / "pairs.json").read_text())["conditions"]


def build_pairs(prepared: Path, conditions: list[str]) -> tuple[dict, dict]:
    """IMOP's pair table {task: {e: {kf: [(ref_e, ref_kf), ...]}}}: the k-th keyframe of a target with the k-th of each
    of its supports (the last keyframe is never a source frame)."""
    index, doc = read_prepared(prepared)
    pairs, stats = {}, {}
    for cond in conditions:
        table, kept, total = {}, 0, 0
        for target, bank in doc[cond].items():
            t = int(target)
            if t not in index:
                continue
            kt = index[t]["frames"]
            for s in bank:
                total += 1
                if s not in index or len(index[s]["frames"]) != len(kt):
                    continue
                kept += 1
                ks = index[s]["frames"]
                for a, b in zip(kt[:-1], ks[:-1]):
                    table.setdefault(t, {}).setdefault(int(a), []).append((int(s), int(b)))
        pairs[cond] = table
        stats[cond] = {"support_pairs": total, "equal_keyframes": kept, "targets": len(table)}
    return pairs, stats


def pair_dataset(clouds: Path, prepared: Path, condition: str, size: int, dlib, cache_dir: Path, **imop_kwargs):
    """IMOP's RLBenchTransitionPairDataset over the OPTIC clouds of one rule (match, object or location)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown rule {condition}")
    pairs, stats = build_pairs(prepared, [condition])
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"pairs_{condition}.pkl"
    with cache.open("wb") as f:
        pickle.dump(pairs, f)
    index, _ = read_prepared(prepared)
    db = KeyframeDB(clouds, [condition], key_ids={e: row["key_ids"] for e, row in index.items()})
    ds = dlib.RLBenchTransitionPairDataset(db, cache_to=str(cache), size=size, **imop_kwargs)
    return ds, stats
