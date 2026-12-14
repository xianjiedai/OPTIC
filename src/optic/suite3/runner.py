"""Suite 3 runner: closed-loop evaluation of the benchmark cases; the first insertion decides.

Each case names a recorded target scene (layout, goal socket, exact plug start pose), a support demonstration, the
policy seed and a 200-step budget at 10 Hz. The runner rebuilds the target scene, sends the support to the policy
server (optic.policy), steps one bounded OSC_POSE action per step and stops at the first insertion into any socket:
success means that socket is the goal. It also records which socket's selection zone the plug tip entered first.

One process evaluates one scene variant (standard, new_colours, wide_65mm); select cases accordingly. --data is the
suite directory (DATA/suite3, or the round directory DATA/suite3_roundK of tools/make_suite3_rounds.py); its
meta/scenes.jsonl gives each target's plug start.
Each case writes a results.jsonl row and an npz with the states, the executed actions and the plug tip position after
every step (tip_xyz) with the three socket entries (lane_entry_xyz). A policy server that declares observation extras
(optic.extras) gets them with --extras (its ready file).
Usage: python -m optic.suite3.runner --data DATA/suite3 --cases FILE --port N --mode-id {0,1}
           --output DIR [--extras READY] [--tier T] [--view V] [--limit N] [--videos N]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from optic.extras import ObservationExtras, scene_instruction
from optic.libero import configure_libero_import, ensure_libero_config
from optic.policy import PolicyClient

NATIVE_FPS = 10
SELECTION_DEPTH_M = -0.025   # tip within 25 mm in front of the entry plane (inside is positive)
SELECTION_RADIUS_M = 0.020


class Suite3Environment:
    """The Suite 3 scene at its native 10 Hz; observations are the recorded policy-image convention."""

    def __init__(self, *, max_native_steps: int, camera_size: int = 256,
                 extras: ObservationExtras | None = None) -> None:
        configure_libero_import()
        import optic.suite3.env as task_module
        from optic.suite3.camera_schema import CAMERA_MANIFEST
        from libero.libero.envs.env_wrapper import ControlEnv
        self.camera_manifest = CAMERA_MANIFEST
        self.env = ControlEnv(
            bddl_file_name=str(Path(task_module.__file__).with_name("match_color_cable_to_panel.bddl")),
            robots=["Panda"], use_camera_obs=True, use_object_obs=False,
            has_offscreen_renderer=True, camera_names=[entry["sim_name"] for entry in CAMERA_MANIFEST["cameras"]],
            camera_heights=camera_size, camera_widths=camera_size,
            control_freq=NATIVE_FPS, horizon=max_native_steps + 1, ignore_done=True,
        )
        self.extras = extras  # optic.extras.ObservationExtras of the policy server, or None
        if extras is not None and extras.adds_cameras:
            self.env.env.set_xml_processor(extras.scene_xml)  # the scene model that reset() builds gets the cameras

    def observation(self, raw: dict) -> dict:
        from optic.policy import observation_state
        result = {entry["key"]: np.ascontiguousarray(raw[entry["observation_key"]][::-1, ::-1])
                  for entry in self.camera_manifest["cameras"]}
        result["state"] = observation_state(raw)
        return result

    def reset(self, case: dict, initialization: dict) -> dict:
        task = self.env.env
        task.configure_episode(port_order=case["port_order"], target_lane=case["target_lane"], cable_lane=1,
                               seed=case["start_seed"])
        x, y, _ = initialization["connector_root_xyz"]
        task.configure_start_pose((x, y, initialization["yaw_radians"]))  # the recorded target start pose
        raw = self.env.reset()
        if float(task.control_freq) != NATIVE_FPS:
            raise ValueError("Native physics frequency changed")
        if self.env.check_success():
            raise ValueError("Target is already inserted before the first action")
        if self.extras is not None:
            self.extras.start(self.env.sim)
        return self.observation(raw)

    def step(self, action: np.ndarray) -> dict:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
            raise ValueError("Expected a finite native OSC_POSE action[7] within [-1, 1]")
        raw, _, _, _ = self.env.step(action)
        return self.observation(raw)

    def close(self) -> None:
        self.env.close()


def classify(lane, case):
    """Which rule a chosen socket is consistent with (match view: correct or not)."""
    if lane is None:
        return "none"
    if case["view"] == "match":
        return "correct" if lane == case["target_lane"] else "other"
    color, position = case["color_rule_answer"], case["position_rule_answer"]
    return "color_rule" if lane == color and lane != position else \
           "position_rule" if lane == position and lane != color else \
           "both_rules" if lane == color else "other"


def run_case(client: PolicyClient, case: dict, data: Path, scenes: dict, *, mode_id: int, video: Path | None,
             return_trace: bool = False):
    import cv2
    from optic.suite3.env import PLUG_NAME
    from optic.dataset import episode_path
    extras = getattr(client, "extras", None)
    instruction = scene_instruction(data, case["target_episode"]) if extras and extras.instruction else None
    response = client.reset(str(episode_path(data, case["support_episode"])), mode_id, case["policy_seed"],
                            instruction=instruction)
    budget = case["max_native_steps"]
    if "trained_context_frames" in response and \
            response["trained_context_frames"] - response["support_encoded_frames"] < budget:
        raise ValueError("The policy's context cannot hold the support and the full rollout budget")
    environment = Suite3Environment(max_native_steps=budget, extras=extras)
    writer = None
    start = time.monotonic()
    try:
        task = environment.env.env
        observation = environment.reset(case, scenes[case["target_episode"]]["initialization"])
        model, sim = environment.env.sim.model, environment.env.sim.data
        tip_id = model.site_name2id(f"{PLUG_NAME}_insertion_tip")
        lanes = []
        for k in range(3):
            entry_id = model.site_name2id(task.port_entry_site(k))
            lanes.append((sim.site_xpos[entry_id].copy(), sim.site_xmat[entry_id].reshape(3, 3)[:, 2].copy()))
        if video is not None:
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), NATIVE_FPS, (768, 256))
        selected = first_inserted = None
        steps, states, actions, tips = 0, [], [], []
        for step in range(budget):
            if writer is not None:
                frame = np.concatenate([observation[k] for k in ("image", "wrist_image", "agentview_image")], axis=1)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            states.append(observation["state"].copy())
            action = np.clip(client.predict(observation)[0], -1.0, 1.0)  # the first row; clipped once at the controller
            actions.append(action.copy())
            observation = environment.step(action)
            client.record_executed_action(action)
            steps = step + 1
            tip = sim.site_xpos[tip_id]
            tips.append(tip.copy())
            if selected is None:
                for k, (entry, axis) in enumerate(lanes):
                    depth = -float(np.dot(tip - entry, axis))
                    radial = float(np.linalg.norm(tip - entry + depth * axis))
                    if depth >= SELECTION_DEPTH_M and radial <= SELECTION_RADIUS_M:
                        selected = {"lane": k, "step": steps}
                        break
            occupied = task.insertion_lane()
            if occupied is not None:
                first_inserted = {"lane": int(occupied), "step": steps}
                break  # the first insertion decides the outcome
    finally:
        if writer is not None:
            writer.release()
        if extras is not None:
            extras.close()
        environment.close()
    chosen = None if selected is None else selected["lane"]
    inserted = None if first_inserted is None else first_inserted["lane"]
    result = {"evaluation_job_id": case["evaluation_job_id"], "tier": case["tier"], "view": case["view"],
              "mode_id": mode_id, "target_episode": case["target_episode"], "support_episode": case["support_episode"],
              "selected_lane": chosen, "selected_step": None if selected is None else selected["step"],
              "selected_class": classify(chosen, case), "first_inserted_lane": inserted,
              "first_inserted_step": None if first_inserted is None else first_inserted["step"],
              "inserted_class": classify(inserted, case), "selection_correct": chosen == case["target_lane"],
              "success": inserted == case["target_lane"], "steps": steps, "max_steps": budget,
              "policy_seed": case["policy_seed"], "policy": {k: v for k, v in response.items() if k != "status"},
              "wall_seconds": round(time.monotonic() - start, 1)}
    # Plug tip after every executed step and the socket entries; never policy input.
    trace = {"tip_xyz": np.asarray(tips), "lane_entry_xyz": np.asarray([entry for entry, _ in lanes])}
    if not return_trace:
        return result, np.asarray(states), np.asarray(actions)
    return result, np.asarray(states), np.asarray(actions), trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True,
                        help="the suite directory: DATA/suite3 (round K > 0: DATA/suite3_roundK)")
    parser.add_argument("--cases", type=Path, required=True,
                        help="benchmarks/suite3/cases.jsonl or benchmarks/suite3/cases_l3.jsonl")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--mode-id", type=int, choices=(0, 1), required=True, help="the model's own rule token")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extras", type=Path, help="the policy server's ready file, if it declares observation extras")
    parser.add_argument("--tier", help="select one tier of the case file, e.g. seen_scene, new_colour, l3_65mm")
    parser.add_argument("--view", choices=("match", "object", "location"))
    parser.add_argument("--limit", type=int, help="first N selected cases (engineering checks)")
    parser.add_argument("--videos", type=int, default=0, help="record the first N selected cases")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous evaluations; choose a new directory")
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    cases = [c for c in cases if args.tier in (None, c["tier"]) and args.view in (None, c["view"])][:args.limit]
    variants = {c["scene_variant"] for c in cases}
    if len(variants) != 1:
        raise ValueError(f"Select cases of exactly one scene variant per process, got {sorted(map(str, variants))}")
    scenes = {}
    with (args.data / "meta/scenes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            scenes[row["episode_index"]] = row
    ensure_libero_config()
    from optic.suite3 import ood_variants
    configure_libero_import()
    ood_variants.apply(variants.pop())
    extras = ObservationExtras.from_ready_file(args.extras) if args.extras else None
    args.output.mkdir(parents=True)
    client = PolicyClient("127.0.0.1", args.port, extras=extras)
    results = []
    try:
        for index, case in enumerate(cases):
            tag = case["evaluation_job_id"].split(":", 1)[1].replace(":", "-")
            video = args.output / f"{tag}.mp4" if index < args.videos else None
            result, states, actions, trace = run_case(client, case, args.data, scenes, mode_id=args.mode_id, video=video,
                                                       return_trace=True)
            np.savez_compressed(args.output / f"{tag}.npz", states=states, actions=actions, **trace)
            with (args.output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            results.append(result)
            print(json.dumps({k: result[k] for k in ("evaluation_job_id", "success", "first_inserted_lane")}), flush=True)
    finally:
        client.close()
    summary = {"cases": len(results), "success": sum(r["success"] for r in results),
               "by_cell": {}}
    for r in results:
        cell = summary["by_cell"].setdefault(f"{r['tier']}/{r['view']}", {"success": 0, "trials": 0})
        cell["success"] += r["success"]
        cell["trials"] += 1
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
