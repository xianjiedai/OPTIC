"""Training samples in upstream Instant-Fold's batch layout, from converted training episodes and the training pairs.

Converted episode (convert.py), episodes/ep<index>.h5, kept frames only (common.downsample):
  rgb (N, 256, 256, 3) uint8, depth (N, 256, 256) float16 metres, mask (N, 256, 256) bool (task objects),
  states (N, 10) float32 (common.py), frames (N,) native frame index, keyframes (k,) indices into the N kept frames,
  K (3, 3) agentview intrinsics.

One sample = upstream RGBDDataset.__getitem__ for one hand, with OPTIC's pairing instead of upstream's demo choice:
  upstream's epoch has one sample per training trajectory (len(dataset) = number of trajectories) with the current
  frame t drawn uniformly in [nhist, max(nhist, N - 2)]; here sample key = epoch * n_targets + i draws t from a
  generator seeded by (seed, epoch, i), so runs are reproducible and resumable. proprio = states[t] (nhist 1),
  gt_trajectory = states[t+1 : t+1+H] as upstream relative actions (xyz deltas; rot6d absolute; closed as is),
  padded past the episode end like upstream (zero deltas, last gripper / rotation), trajectory_mask marks valid steps,
  keyframe_target_pose = states[next keyframe after t] (absolute; the model makes the xyz relative),
  demo = the support's keyframes: rgb, depth, mask, states. The support is supports[target][epoch % K] of the suite's
  training pairs (pairs.json), the benchmark's pairing rule with an epoch as the pass.
Upstream's cloth-specific augmentations (disturbance, inter-subfold reopen,
closed-start, gripper occlusion, window crops) are off in upstream's paper config (probabilities 0) and are not used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ifold_optic.common import HORIZON, NHIST


def episode_path(root: Path, index: int) -> Path:
    return Path(root) / "episodes" / f"ep{index:06d}.h5"


def relative_trajectory(future: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Upstream to_relative_action for 10-D states: xyz -> deltas from the previous step (anchor first)."""
    prev = np.concatenate([anchor[None], future[:-1]], 0)
    out = future.copy()
    out[:, :3] = future[:, :3] - prev[:, :3]
    return out


def target_sample(states: np.ndarray, keyframes: np.ndarray, t: int, horizon: int = HORIZON) -> dict:
    """The proprio / trajectory / keypose part of one sample (numpy, one hand axis added)."""
    T = len(states)
    end_t = min(t + horizon, T - 1)
    actual = end_t - t
    gt = np.zeros((horizon, states.shape[1]), np.float32)
    gt[:actual] = relative_trajectory(states[t + 1:end_t + 1], states[t])
    if actual < horizon:
        gt[actual:, 3:] = gt[actual - 1, 3:]          # rot6d and gripper repeat; xyz deltas stay 0
    mask = np.zeros(horizon, np.float32)
    mask[:actual] = 1.0
    nxt = int(np.searchsorted(keyframes, t, side="right"))
    nxt = min(nxt, len(keyframes) - 1)
    return {"proprio": states[t][None, None].astype(np.float32),     # (nhist=1, nhand=1, 10)
            "gt_trajectory": gt[:, None], "trajectory_mask": mask,
            "keyframe_target_pose": states[keyframes[nxt]][None].astype(np.float32)}   # (nhand=1, 10)


UNIFIED_RULES = ("object", "location")   # rule id = position: 0 object, 1 location (ICRT unified convention)


class ExplicitPairDataset:
    """Upstream-epoch samples with explicit training pairs; index with key = epoch * len(dataset) + item position.

    condition "unified": the items are every (rule, target) of the object and the location pairs (the unified
    model: both follow relations of the same targets, twice the sequences of a single-rule model); each sample carries
    its rule id ("mode"). Single-rule samples carry mode 0, which the single-rule models ignore."""

    def __init__(self, root: Path, condition: str, horizon: int = HORIZON, max_h5_handles: int = 64, seed: int = 0):
        self.root, self.horizon, self.seed = Path(root), horizon, seed
        pairs = json.loads((self.root / "pairs.json").read_text())
        rules = UNIFIED_RULES if condition == "unified" else (condition,)
        self.banks = {r: {int(k): [int(s) for s in v] for k, v in pairs["conditions"][r].items()} for r in rules}
        index = json.loads((self.root / "episodes.json").read_text())
        self.meta = {int(r["episode_index"]): r for r in index}
        self.items = [(mode if condition == "unified" else 0, r, target)
                      for mode, r in enumerate(rules) for target in sorted(self.banks[r])]
        self.targets = [target for _, _, target in self.items]
        self._handles, self.max_handles = {}, max_h5_handles
        self._small = {}

    def __len__(self) -> int:
        """Samples per upstream epoch: one per training trajectory (per rule and trajectory for unified)."""
        return len(self.items)

    def key_item(self, key: int) -> tuple[int, int, int]:
        """key -> (epoch, target, t)."""
        epoch, i = divmod(int(key), len(self.targets))
        target = self.targets[i]
        rng = np.random.default_rng((self.seed, epoch, i))
        t = int(rng.integers(NHIST, max(NHIST, self.meta[target]["kept"] - 2) + 1))
        return epoch, target, t

    def _h5(self, index: int, pinned: tuple = ()):
        """LRU cache of open h5 files; never closes a file of the sample being read (pinned)."""
        import h5py
        if index in self._handles:
            self._handles[index] = self._handles.pop(index)          # most recently used last
            return self._handles[index]
        while len(self._handles) >= self.max_handles:
            victim = next((k for k in self._handles if k not in pinned and k != index), None)
            if victim is None:
                break
            self._handles.pop(victim).close()
        self._handles[index] = h5py.File(episode_path(self.root, index), "r")
        return self._handles[index]

    def _states(self, index: int, pinned: tuple = ()):
        if index not in self._small:
            f = self._h5(index, pinned)
            self._small[index] = (f["states"][:], f["keyframes"][:], f["K"][:])
        return self._small[index]

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = {}
        return state

    def __getitem__(self, key: int) -> dict:
        epoch, target, t = self.key_item(key)
        mode, rule, _ = self.items[int(key) % len(self.items)]
        bank = self.banks[rule][target]
        support = bank[epoch % len(bank)]
        pinned = (target, support)
        states, keyframes, K = self._states(target, pinned)
        s_states, s_keyframes, _ = self._states(support, pinned)
        f = self._h5(target, pinned)
        g = self._h5(support, pinned)
        sample = target_sample(states, keyframes, t, self.horizon)
        kf = [int(k) for k in s_keyframes]
        sample.update({
            "curr_rgb": f["rgb"][t], "curr_depth": f["depth"][t].astype(np.float32), "curr_mask": f["mask"][t],
            "demo_rgb": g["rgb"][kf], "demo_depth": g["depth"][kf].astype(np.float32), "demo_mask": g["mask"][kf],
            "demo_states": s_states[kf][:, None].astype(np.float32), "K": K.astype(np.float32),
            "target": target, "support": support, "t": t, "mode": np.int64(mode)})
        return sample


def collate(batch: list[dict]) -> dict:
    """Upstream collate_rgbd: pad the demo keyframes to the longest in the batch, stack the rest."""
    import torch
    B, L = len(batch), max(len(s["demo_rgb"]) for s in batch)
    first = batch[0]
    out = {}
    for key in ("demo_rgb", "demo_depth", "demo_mask", "demo_states"):
        arr = np.zeros((B, L) + first[key].shape[1:], dtype=first[key].dtype)
        for i, s in enumerate(batch):
            arr[i, :len(s[key])] = s[key]
        out[key] = torch.from_numpy(arr)
    frame_mask = np.zeros((B, L), dtype=bool)
    for i, s in enumerate(batch):
        frame_mask[i, :len(s["demo_rgb"])] = True
    out["demo_frame_mask"] = torch.from_numpy(frame_mask)
    for key in ("curr_rgb", "curr_depth", "curr_mask", "gt_trajectory", "proprio", "trajectory_mask", "K",
                "keyframe_target_pose", "mode"):
        out[key] = torch.from_numpy(np.stack([s[key] for s in batch]))
    out["ids"] = [(s["target"], s["support"], s["t"]) for s in batch]
    return out
