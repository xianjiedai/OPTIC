"""Instant-Fold policy server for OPTIC's evaluation (Suites 1, 2 and 3 at 10 Hz), framed JSON on 127.0.0.1.

Protocol (src/optic/policy.py) with observation extras (src/optic/extras.py): the ready file declares EXTRAS, so
every predict request carries the world pose of the grip site and, when the server asked for them, the live
`agentview` RGB, depth and segmentation (256x256, collision geoms drawn as in the training renders) with the camera's
parameters; the first predict request after a reset also carries the scene's geom table, which gives the task-object
mask (ifold_optic.render). The server serves one runner connection and exits when it disconnects.

Per query (upstream policy_server and pyflex_client, one hand):
  inputs   current frame: rgb * mask, depth * mask, K, proprio = [xyz, rot6d, closed] in the camera frame;
           demo: the support's keyframes, read from its render (ifold_optic.render, RENDERS/episode_XXXXXX.npz),
           masked the same way, with their states. closed is the gripper command (as in training: closed[t] =
           action[t-1] > 0).
  output   keypose + 4 future poses: xyz deltas (cumulated from the current position, upstream policy_server),
           absolute rot6d, closed. The first EXECUTE_STEPS = 2 poses are executed, then the policy is queried again
           (upstream pyflex_client num_actions_to_execute = 2). The keypose is an auxiliary output and is not executed.
Action interface (upstream moves its pickers to each pose directly):
  - each pose is tracked with bounded OSC_POSE deltas (pose error / controller output limit, clipped to [-1, 1])
    until within TRACK_POS_M / TRACK_ROT_RAD or TRACK_MAX_STEPS steps were spent on it;
  - a change of the gripper command holds the arm at its current target for 3 to GRIP_HOLD_STEPS steps, until the
    fingers stop moving (upstream's pickers grasp instantly). Gripper: -1 open, +1 close.
Each predict returns the action of this step, one row. The camera renders are needed only when the policy is
queried: a reply has "render_next" true exactly when the next step queries (the current plan is used up and the
gripper is not held), so the runner renders only then.

The server seeds numpy and torch with the case's policy seed at every reset; the flow sampler's noise is then fixed,
so a case's rollout depends only on the checkpoint, the case and the GPU type. A model trained on several rules
(unified) gets the case's mode id (0 object / match, 1 location); single-rule models have no mode input.

--empty-context evaluates the model without a demonstration. Instant-Fold cannot encode a context of length 0 without
changes to its code, so the case's support is never read and every query passes the current frame (masked like the
current input, with the current state) as a one-frame demonstration whose frame mask is False: the scene fusion and
the state-event memory see none of its tokens, and only the model's 4 demonstration-summary tokens, which do not read
the frame mask, remain; they summarise the current frame. No demonstration enters, but the context is not empty.

Usage: python -m ifold_optic.policy_server --run RUN --renders RENDERS/suiteN --ready READY.json [--checkpoint CKPT]
           [--code third_party/instant_fold] [--port 0] [--device cuda] [--empty-context]
--run RUN: a training run directory of ifold_optic.train (config.json; default checkpoint RUN/ema_epoch667.pt).
--renders is not needed with --empty-context.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import time

import numpy as np

from ifold_optic.common import (CAMERA, EXECUTE_STEPS, HORIZON, IMAGE_SIZE, cv_from_world, intrinsics,
                                matrix_from_rot6d, state_vectors)

UPSTREAM = Path(__file__).resolve().parents[3] / "third_party/instant_fold"
SITE = "gripper0_grip_site"
EXTRAS = {"cameras": {CAMERA: ["rgb", "depth", "segmentation"]}, "camera_size": IMAGE_SIZE,
          "geom_groups": [1, 1, 1, 0, 0, 0], "geoms": True, "sites": [SITE]}
OSC_POS_MAX_M = 0.05      # robosuite OSC_POSE output_max (LIBERO default controller)
OSC_ROT_MAX_RAD = 0.5
TRACK_POS_M = 0.004
TRACK_ROT_RAD = 0.05
TRACK_MAX_STEPS = 3
GRIP_HOLD_STEPS = 6
CV_FROM_GL_COLUMNS = np.array([1.0, -1.0, -1.0])  # extrinsics rotation = MuJoCo cam_xmat with columns y, z negated


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def demo_from_npz(npz_path: Path) -> dict:
    """A support episode's render -> its keyframes as model inputs (numpy, masked like training)."""
    from ifold_optic.convert import episode_arrays
    with np.load(npz_path) as z:
        e = episode_arrays(z)
    kf = e["keyframes"]
    m = e["mask"][kf].astype(np.float32)
    return {"rgb": e["rgb"][kf].astype(np.float32) * m[..., None], "depth": e["depth"][kf].astype(np.float32) * m,
            "states": e["states"][kf][:, None].astype(np.float32), "K": e["K"].astype(np.float32),
            "keyframes": len(kf), "kept": len(e["states"])}


def support_episode(support_path: str) -> int:
    match = re.fullmatch(r"episode_(\d+)\.parquet", Path(support_path).name)
    if match is None:
        raise ValueError(f"not an OPTIC episode file: {support_path}")
    return int(match.group(1))


def object_table(geoms: dict) -> np.ndarray:
    """Per geom id: True for the task objects (role "object" of the scene's geom table)."""
    return np.asarray(geoms["geom_role"]) == "object"


def camera_frame(block: dict) -> dict:
    """One camera of a predict request's extras in the camera's own orientation (the renders are stored mirrored
    like the dataset images), with MuJoCo's cam_xpos / cam_xmat."""
    from optic.extras import decode_array
    frame = {key: np.ascontiguousarray(decode_array(block[key])[:, ::-1]) for key in ("rgb", "depth", "segmentation")}
    pose = np.asarray(block["extrinsics"], dtype=np.float64)
    frame.update(cam_fovy=float(block["fovy"]), cam_pos=pose[:3, 3].copy(), cam_mat=pose[:3, :3] * CV_FROM_GL_COLUMNS)
    return frame


class IFoldPolicy:
    """The trained model and its normalizers; query() maps one observation to camera-frame poses."""

    def __init__(self, code: Path, run: Path, checkpoint: Path, device: str = "cuda"):
        import torch
        from ifold_optic.model import build_model
        self.torch, self.device = torch, device
        cfg = json.loads((Path(run) / "config.json").read_text())
        norm = cfg["norm_stats"]
        self.unified = bool(cfg["model"].get("mode_token"))
        self.model, _ = build_model(code, device=device, **({"mode_token": True} if self.unified else {}))
        self.model.set_workspace_normalizer(torch.tensor([norm["traj_min"], norm["traj_max"]], device=device),
                                            torch.tensor([norm["keypose_min"], norm["keypose_max"]], device=device))
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def query(self, demo: dict, rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray, state10: np.ndarray,
              mode: int | None = None, frame_valid: bool = True):
        """-> (keypose (10,), trajectory (H, 10)); xyz absolute in the camera frame, rot6d absolute, closed {0,1}.
        mode: the unified model's rule id (0 object / match, 1 location); ignored by single-rule models.
        frame_valid: the demonstration's frame mask (False for the pseudo-demonstration of --empty-context)."""
        torch, dev = self.torch, self.device
        m = mask.astype(np.float32)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)[None]  # noqa: E731
        L = demo["rgb"].shape[0]
        with torch.no_grad(), (torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda")
                               else __import__("contextlib").nullcontext()):
            kp, traj = self.model.sample(
                t(demo["rgb"]), t(demo["depth"]), t(demo["K"]), t(demo["states"]),
                t(rgb.astype(np.float32) * m[..., None]), t(depth.astype(np.float32) * m), t(demo["K"]),
                t(state10[None, None].astype(np.float32)),
                demo_frame_mask=torch.full((1, L), frame_valid, dtype=torch.bool, device=dev), horizon=HORIZON,
                mode=torch.tensor([int(mode)], device=dev) if self.unified else None)
        kp = kp[0, 0, 0].float().cpu().numpy()
        traj = traj[0, :, 0].float().cpu().numpy()
        traj[:, :3] = state10[:3] + np.cumsum(traj[:, :3], 0)      # upstream: absolute = current + cumsum(delta)
        kp[:3] = state10[:3] + kp[:3]
        return kp, traj


class IFoldSession:
    """One runner connection: reset / predict / record."""

    def __init__(self, policy: IFoldPolicy, renders: Path | None, identity: dict, empty_context: bool = False):
        self.policy, self.identity, self.empty_context = policy, identity, bool(empty_context)
        self.renders = None if renders is None else Path(renders)
        self._demo_cache: dict[int, dict] = {}
        self.objects = None
        self.case = None

    def reset(self, support_path, mode_id, seed: int, stride: int = 1) -> dict:
        if isinstance(support_path, list):
            raise ValueError("Instant-Fold takes one demonstration")
        if stride != 1:
            raise ValueError(f"stride {stride} is not supported")
        self._log_case()
        episode = support_episode(support_path)
        if self.empty_context:  # the support is never read
            self.demo = None
        else:
            if episode not in self._demo_cache:
                path = self.renders / f"episode_{episode:06d}.npz"
                if not path.is_file():
                    raise FileNotFoundError(f"no render of support episode {episode}: {path} (scripts/render.sh)")
                self._demo_cache[episode] = demo_from_npz(path)
            self.demo = self._demo_cache[episode]
        if self.policy.unified and mode_id not in (0, 1):
            raise ValueError(f"the unified model needs mode_id 0 or 1, got {mode_id!r}")
        self.mode_id = mode_id
        np.random.seed(seed)
        self.policy.torch.manual_seed(seed)
        self.plan, self.index, self.on_target = [], 0, 0
        self.grip_cmd, self.hold, self.last_gap = -1.0, 0, None
        self.objects = None
        self.case = {"support_episode": episode, "seed": seed, "steps": 0, "queries": 0, "empty_masks": 0}
        if self.demo is None:
            return {**self.identity, "num_demos": 0, "support_episode": episode, "mode_id": mode_id,
                    "mode_used": self.policy.unified, "seed": seed}
        return {**self.identity, "num_demos": 1, "support_episode": episode,
                "support_keyframes": self.demo["keyframes"], "support_kept_frames": self.demo["kept"],
                "mode_id": mode_id, "mode_used": self.policy.unified, "seed": seed}

    def predict(self, observation: dict) -> dict:
        if self.case is None:
            raise RuntimeError("predict before reset")
        state = np.asarray(observation["state"], dtype=np.float32)
        extras = observation.get("extras", {})
        if "geoms" in extras:
            self.objects = object_table(extras["geoms"])
        site = extras["sites"][SITE]
        self.eef = np.eye(4)
        self.eef[:3, 3] = np.asarray(site["position"], dtype=np.float64)
        self.eef[:3, :3] = np.asarray(site["rotation"], dtype=np.float64)
        self.frame = extras.get("cameras", {}).get(CAMERA)
        self.case["steps"] += 1
        gap = float(state[6] - state[7])
        action = self._action(gap)
        render_next = self.hold == 0 and self.index >= len(self.plan)
        return {"actions": [action.tolist()], "render_next": bool(render_next)}

    def record(self, action) -> dict:
        return {}

    # -- internals -------------------------------------------------------------------------------------------------
    def _action(self, gap: float) -> np.ndarray:
        if self.hold > 0:  # gripper actuating, arm still: at least 3 steps, then until the fingers stop moving
            settled = self.last_gap is not None and abs(gap - self.last_gap) < 1e-3 and self.hold < GRIP_HOLD_STEPS - 1
            self.last_gap = gap
            if not settled:
                self.hold -= 1
                return self._track(self.plan[self.index][0], advance=False)
            self.hold = 0
        if self.index >= len(self.plan):
            self._query()
        target, grip = self.plan[self.index]
        if grip != self.grip_cmd:
            self.grip_cmd, self.hold, self.last_gap = grip, GRIP_HOLD_STEPS, gap
            return self._track(target, advance=False)
        return self._track(target, advance=True)

    def _track(self, target: np.ndarray, *, advance: bool) -> np.ndarray:
        from scipy.spatial.transform import Rotation
        T_cur = self.eef
        action = np.zeros(7, np.float32)
        dp = target[:3, 3] - T_cur[:3, 3]
        dr = Rotation.from_matrix(target[:3, :3] @ T_cur[:3, :3].T).as_rotvec()
        action[:3] = np.clip(dp / OSC_POS_MAX_M, -1, 1)
        action[3:6] = np.clip(dr / OSC_ROT_MAX_RAD, -1, 1)
        action[6] = self.grip_cmd
        if advance:
            self.on_target += 1
            if (np.linalg.norm(dp) < TRACK_POS_M and np.linalg.norm(dr) < TRACK_ROT_RAD) or \
                    self.on_target >= TRACK_MAX_STEPS:
                self.index, self.on_target = self.index + 1, 0
        return action

    def _query(self) -> None:
        if self.frame is None:
            raise RuntimeError("the policy queries at a step without camera renders (render_next)")
        if self.objects is None:
            raise RuntimeError("no geom table since the reset")
        cam = camera_frame(self.frame)
        T_cv_w = cv_from_world(cam["cam_pos"], cam["cam_mat"])
        seg = cam["segmentation"]
        mask = (seg >= 0) & self.objects[np.clip(seg, 0, None)]
        if not mask.any():
            self.case["empty_masks"] += 1
        state10 = state_vectors(self.eef[None], np.array([float(self.grip_cmd > 0)]), T_cv_w)[0]
        K = intrinsics(cam["cam_fovy"])
        depth = np.where(mask, cam["depth"], 0)
        demo = self.demo
        if demo is None:  # --empty-context: the current frame as a one-frame demonstration, masked out below
            m = mask.astype(np.float32)
            demo = {"rgb": (cam["rgb"].astype(np.float32) * m[..., None])[None],
                    "depth": (depth.astype(np.float32) * m)[None],
                    "states": state10[None, None].astype(np.float32), "K": np.asarray(K, np.float32)}
        elif not np.allclose(K, demo["K"], atol=1e-4):
            raise ValueError("live agentview intrinsics differ from the support's")
        kp, traj = self.policy.query(demo, cam["rgb"], depth, mask, state10, mode=self.mode_id,
                                     frame_valid=self.demo is not None)
        self.case["queries"] += 1
        T_w_cv = np.linalg.inv(T_cv_w)
        self.plan = []
        for row in traj[:EXECUTE_STEPS]:
            T = np.eye(4)
            T[:3, :3] = T_w_cv[:3, :3] @ matrix_from_rot6d(row[3:9])
            T[:3, 3] = T_w_cv[:3, :3] @ row[:3] + T_w_cv[:3, 3]
            self.plan.append((T, 1.0 if row[9] > 0.5 else -1.0))
        self.index, self.on_target = 0, 0

    def _log_case(self) -> None:
        if self.case is not None:
            print(json.dumps({"case": self.case}), flush=True)

    def close(self) -> None:
        self._log_case()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="training run directory (config.json)")
    parser.add_argument("--checkpoint", type=Path, help="EMA weights (default RUN/ema_epoch667.pt)")
    parser.add_argument("--renders", type=Path, help="the suite's renders (scripts/render.sh)")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--code", type=Path, default=UPSTREAM, help="kelthuzadyl/Instant-Fold checkout (9daad24)")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--empty-context", action="store_true",
                        help="no demonstration: the masked current frame as the context (the support is not read)")
    args = parser.parse_args()
    checkpoint = (args.checkpoint or args.run / "ema_epoch667.pt").resolve()
    if args.ready.exists():
        raise FileExistsError("A new server needs a new readiness record")
    if not args.empty_context and (args.renders is None or not args.renders.is_dir()):
        raise FileNotFoundError(f"no renders in {args.renders} (scripts/render.sh)")
    import torch
    torch.set_num_threads(2)  # the model runs on the GPU; the runners need the CPU
    from optic.policy import receive_json, send_json
    policy = IFoldPolicy(args.code, args.run, checkpoint, args.device)
    identity = {"policy": "instant_fold", "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
                "unified": policy.unified, "execute_steps": EXECUTE_STEPS, "empty_context": args.empty_context}
    session = IFoldSession(policy, args.renders, identity, args.empty_context)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
        listener.listen(1)
        ready = {"pid": os.getpid(), "port": listener.getsockname()[1], "extras": EXTRAS, **identity}
        temporary = args.ready.with_suffix(".tmp")
        temporary.write_text(json.dumps(ready) + "\n")
        temporary.replace(args.ready)
        print(json.dumps({"status": "ready", **ready}), flush=True)
        connection, _ = listener.accept()  # one runner; the server exits when it disconnects
        with connection:
            started = time.time()
            while True:
                try:
                    request = receive_json(connection)
                except ConnectionError:
                    break
                operation = request.get("operation")
                try:
                    if operation == "reset":
                        response = session.reset(request["support_path"], request["mode_id"], int(request["seed"]),
                                                 int(request.get("stride", 1)))
                    elif operation == "predict":
                        response = session.predict(request["observation"])
                    elif operation == "record":
                        response = session.record(request["action"])
                    else:
                        raise ValueError(f"Unknown operation {operation}")
                    send_json(connection, {"status": "ok", **response})
                except Exception as error:  # report to the runner, then stop serving
                    send_json(connection, {"status": "error", "error": f"{type(error).__name__}: {error}"})
                    print(f"error: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                    break
            session.close()
            print(json.dumps({"status": "disconnected", "seconds": round(time.time() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
