"""IMOP as an OPTIC policy: IMOP's test-time procedure (eval_novel.py EvaluationModelWrapper) for one given support,
and an executor that turns its keyposes into OSC_POSE actions.

Imop (the model):
  load_support: for every keyframe of the support's clouds, the invariant-region network on (t, t+1) gives the source
    key region (prob > 0.1); with fewer than 15 points, the previous keyframe's region carried over by nearest
    neighbours, or the whole cloud (IMOP's fallbacks).
  query: coarse region matching of the source key region against the live cloud -> the target key region (column sums
    of the confidence matrix, max over 5 neighbours, > 0.1; none found -> the whole clouds), fine matching of the two
    regions -> the support's next gripper frame moved into the live scene -> the next pose, and the support's next
    gripper state. One query per support keyframe, in order.
  Not used: IMOP's RLBench heuristics (HDBSCAN clustering for four tasks, colour-word position masks, choosing the
  demonstration by language, per-task gripper / collision overrides, folding target heights below the RLBench table).
  The position mask is -1 everywhere.

Executor: IMOP moves to each keypose with a motion planner; OPTIC has none, so the arm goes there in a straight line:
the pose error is cut into steps of at most STEP_M / STEP_RAD and each step is tracked with bounded OSC_POSE deltas,
the last one until within TRACK_POS_M / TRACK_ROT_RAD or FINAL_MAX_STEPS. A changed gripper command then holds the
arm until the fingers stop (3 to GRIP_HOLD_STEPS steps), as IMOP's discrete gripper, before the next query. After the
last keyframe the arm holds its pose. Every action is one runner step.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imop_optic.common import CLOSED, OPEN, frame_item, pose7

OSC_POS_MAX_M = 0.05      # robosuite OSC_POSE output_max (the OPTIC controller)
OSC_ROT_MAX_RAD = 0.5
STEP_M = 0.015            # straight-line waypoint spacing, about the demonstrations' speed at 10 Hz
STEP_RAD = 0.08
TRACK_STEPS = 2           # runner steps per intermediate waypoint
TRACK_POS_M = 0.005
TRACK_ROT_RAD = 0.05
FINAL_MAX_STEPS = 30
GRIP_HOLD_STEPS = 6
KEY_THRESHOLD = 0.1       # IMOP: prob > 0.1
MIN_KEY_POINTS = 15       # IMOP's fallback threshold


def checkpoints(run: Path, model: str) -> dict:
    """The three networks of a model of one rule in a run directory of scripts/train_suite.sh."""
    run = Path(run)
    return {"invariant_region": run / "invariant_region" / "last.pth",
            "region_match": run / f"region_match_{model}" / "last.pth",
            "region_match_fine": run / f"region_match_fine_{model}" / "last.pth"}


class Imop:
    def __init__(self, *, imop: Path, checkpoints: dict, device: str = "cuda"):
        from imop_optic.compat import upstream_modules
        network, self.dlib, self.glib, self.icp = upstream_modules(imop)
        import torch
        self.torch = torch
        self.device = torch.device(device)
        torch.set_grad_enabled(False)

        def load(cls, path):
            m = cls()
            state = torch.load(path, map_location="cpu", weights_only=False)["model"]
            m.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
            return m.to(self.device).eval()
        self.invariant_region = load(network.InvariantRegionNetwork, checkpoints["invariant_region"])
        self.region_match = load(network.RegionMatchingNetwork, checkpoints["region_match"])
        self.region_match_fine = load(network.RegionMatchingNetwork_fine, checkpoints["region_match_fine"])
        self.collate = self.dlib.RLBenchCollator(use_segmap=False, training=False)
        self.references, self.cursor, self.last_info = [], 0, {}

    def _run(self, net, sample):
        batch = self.dlib.to_device(self.collate([sample]), self.device)
        return net(batch)

    def _knn(self, query, base, k):
        _, idx = self.icp.knn(np.asarray(query, np.float32), np.asarray(base, np.float32), k=k)
        return idx

    def _smoothen(self, pcd, prob, neighbors=5):
        idx = self._knn(pcd, pcd, neighbors)
        return prob[idx.flatten()].reshape(-1, neighbors).max(axis=1)

    def load_support(self, npz: Path) -> int:
        """IMOP's reset for one given support: the source key region of every keyframe."""
        from imop_optic.dataset import KeyframeDB
        db, e = KeyframeDB(None, ["support"], files={0: npz}), 0
        self.references, self.cursor = [], 0
        for ind, kf in enumerate(db.get_kfs("support", e, exclude_last=False)):
            src_t = db.get("support", e, kf, training=False)
            src_t1 = db.get("support", e, src_t["kf_t+1"], training=False)
            out = self._run(self.invariant_region, {"src": {"t": src_t, "t+1": src_t1},
                                                    "tgt": {"t": src_t, "t+1": src_t1}, "match": None, "index": None})
            prob = out["output"]["prob_map"].flatten().cpu().numpy()
            ref = {"item": src_t, "next": src_t1, "pcd": src_t["pcd"], "prob": prob, "not_found": False}
            if (prob > KEY_THRESHOLD).sum() < MIN_KEY_POINTS:
                prev = self.references[ind - 1]["mask"] if ind > 0 else None
                if prev is None or prev.sum() < MIN_KEY_POINTS:
                    ref["prob"] = np.ones_like(prob)
                else:
                    idx = self._knn(self.references[ind - 1]["pcd"][prev], ref["pcd"], 3)
                    p = np.zeros_like(prob)
                    p[idx.flatten()] = 1.0
                    ref["prob"] = self._smoothen(ref["pcd"], p)
            ref["mask"] = ref["prob"] > KEY_THRESHOLD
            self.references.append(ref)
        return len(self.references)

    @property
    def finished(self) -> bool:
        return self.cursor >= len(self.references) - 1

    def query(self, cloud: dict, pose_now: np.ndarray, pose0: np.ndarray, open_t: float) -> tuple[np.ndarray, float]:
        """IMOP's act(): the next world pose (4x4) and gripper command (-1 open, +1 close). open_t: the live gripper
        state, OPEN or CLOSED (the last command given), as the training keyframes' open."""
        icp = self.icp
        src = self.references[self.cursor]
        tgt = frame_item(cloud, pose7(pose_now), pose7(pose0), open_t, {0: "background"})
        src_item = dict(src["item"])
        src_item["key_mask"] = src["mask"]
        n_src, n_tgt = len(src_item["pcd"]), len(tgt["pcd"])
        src_item["position_mask"] = np.full(n_src, -1, np.int64)
        tgt["position_mask"] = np.full(n_tgt, -1, np.int64)
        coarse = self._run(self.region_match, {"src": {"t": src_item, "t+1": src["next"]},
                                               "tgt": {"t": tgt, "t+1": tgt}, "match": None, "index": None})
        prob = coarse["output"]["conf_matrix"].reshape(-1, n_tgt).sum(dim=0).flatten().cpu().numpy()
        prob = self._smoothen(tgt["pcd"], prob)
        not_found = bool(np.all(prob < KEY_THRESHOLD)) or bool(src["not_found"])
        src_item["key_mask"] = np.ones(n_src, bool) if not_found else src["mask"]
        tgt["key_mask"] = np.ones(n_tgt, bool) if not_found else prob > KEY_THRESHOLD
        fine = self._run(self.region_match_fine, {"src": {"t": src_item, "t+1": src_item},
                                                  "tgt": {"t": tgt, "t+1": tgt}, "match": None, "index": None})
        est = fine["output"]["predict_frame"][0].cpu().numpy()
        p0, pn = pose7(pose0), pose7(pose_now)
        frame0 = icp.pose7_to_frame(p0)
        X_02t = icp.pose7_to_X(pn) @ icp.inv(icp.pose7_to_X(p0))
        frame_t = icp.h_transform(X_02t, frame0)
        X_t2tp1 = icp.Rt_2_X(*icp.arun(frame_t, est))
        nxt = icp.pose7_to_X(icp.X_to_pose7(X_t2tp1 @ X_02t @ icp.pose7_to_X(p0)))
        self.cursor += 1
        self.last_info = {"not_found": not_found, "src_key_points": int(src["mask"].sum()),
                          "tgt_key_points": int(tgt["key_mask"].sum())}
        return nxt, (1.0 if src_item["open_t+1"] == CLOSED else -1.0)


def straight_line(T_from: np.ndarray, T_to: np.ndarray, step_m: float = STEP_M, step_rad: float = STEP_RAD):
    """Waypoints from T_from to T_to (inclusive of T_to): linear position, slerp orientation."""
    from scipy.spatial.transform import Rotation, Slerp
    dp = np.linalg.norm(T_to[:3, 3] - T_from[:3, 3])
    dr = Rotation.from_matrix(T_to[:3, :3] @ T_from[:3, :3].T).magnitude()
    n = max(1, int(np.ceil(max(dp / step_m, dr / step_rad))))
    slerp = Slerp([0, 1], Rotation.from_matrix(np.stack([T_from[:3, :3], T_to[:3, :3]])))
    out = []
    for s in np.linspace(0, 1, n + 1)[1:]:
        W = np.eye(4)
        W[:3, 3] = (1 - s) * T_from[:3, 3] + s * T_to[:3, 3]
        W[:3, :3] = slerp([s]).as_matrix()[0]
        out.append(W)
    return out


def track(target: np.ndarray, T_cur: np.ndarray, grip: float) -> np.ndarray:
    """The OSC_POSE action towards target: the pose error over the controller's output range, clipped to [-1, 1]."""
    from scipy.spatial.transform import Rotation
    action = np.zeros(7, np.float32)
    action[:3] = np.clip((target[:3, 3] - T_cur[:3, 3]) / OSC_POS_MAX_M, -1, 1)
    action[3:6] = np.clip(Rotation.from_matrix(target[:3, :3] @ T_cur[:3, :3].T).as_rotvec() / OSC_ROT_MAX_RAD, -1, 1)
    action[6] = grip
    return action


class Executor:
    """One rollout: keyposes from `query(T_now, open_t)` (IMOP), executed in straight lines; one action per step.
    `needs_cloud` says whether the next step will query, i.e. needs the live cloud."""

    def __init__(self, query, finished):
        self.query, self.finished = query, finished
        self.plan, self.final_steps, self.grip_cmd, self.hold, self.last_gap = [], 0, -1.0, 0, None
        self.pose0, self.hold_pose, self.next_grip, self.done, self.queries = None, None, None, False, 0

    @property
    def needs_cloud(self) -> bool:
        return self.hold == 0 and not self.plan and not self.done and not self.finished()

    def step(self, T_now: np.ndarray, state: np.ndarray, cloud=None) -> np.ndarray:
        """The action of this step. T_now: the grip-site pose; state: the 8-D OPTIC state (float32); cloud: a callable
        returning the processed live cloud, called only when IMOP queries."""
        if self.pose0 is None:
            self.pose0 = T_now.copy()
        gap = float(state[6] - state[7])
        if self.hold > 0:
            settled = self.last_gap is not None and abs(gap - self.last_gap) < 1e-3 and self.hold < GRIP_HOLD_STEPS - 2
            self.last_gap = gap
            self.hold = 0 if settled else self.hold - 1
            return track(self.hold_pose, T_now, self.grip_cmd)
        if not self.plan:
            if self.done or self.finished():
                self.done = True
                return track(self.hold_pose if self.hold_pose is not None else T_now, T_now, self.grip_cmd)
            self.queries += 1
            target, grip = self.query(cloud(), T_now, self.pose0, CLOSED if self.grip_cmd > 0 else OPEN)
            self.plan, self.final_steps, self.next_grip, self.hold_pose = straight_line(T_now, target), 0, grip, target
        W = self.plan[0]
        action = track(W, T_now, self.grip_cmd)
        dp = np.linalg.norm(W[:3, 3] - T_now[:3, 3])
        from scipy.spatial.transform import Rotation
        dr = Rotation.from_matrix(W[:3, :3] @ T_now[:3, :3].T).magnitude()
        self.final_steps += 1
        last = len(self.plan) == 1
        reached = dp < TRACK_POS_M and dr < TRACK_ROT_RAD
        if reached or (not last and self.final_steps >= TRACK_STEPS) or (last and self.final_steps >= FINAL_MAX_STEPS):
            self.plan.pop(0)
            self.final_steps = 0
            if not self.plan and self.next_grip != self.grip_cmd:
                self.grip_cmd, self.hold, self.last_gap = self.next_grip, GRIP_HOLD_STEPS, gap
        return action
