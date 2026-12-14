"""Suite 2 runner: closed-loop evaluation of the benchmark cases at 10 Hz.

Each case of benchmarks/suite2/cases.jsonl names a target episode (its scene model and exact initial simulator state
are in the dataset's sim/initial_states.parquet), a support episode, a policy seed and a 285-step budget at
10 Hz (a two-demonstration case of benchmarks/suite2/cases_two_demo.jsonl adds a second support, prompted after the
first). The runner restores the start exactly (no settling, no
perturbation) and steps one bounded OSC action per step. At every step it counts where each cup's 9 candies are:
  success        the selected cup has at least 7 candies in the designated receiver, and no other cup has lost 2
                 or more of its own candies before or at that step
  success_loose  the loose rule: 7 candies of the selected cup in the designated receiver at any step
The rollout stops once the selected cup reaches 7 candies in the designated receiver or the budget is spent. The
first cup to lose 2 candies is reported as first_poured_cup.

The policy is reached through the policy-server protocol (optic.policy), with the two 256x256 cameras (rotated by
180 degrees, as recorded) and the 8-D state as its only inputs, unless its server declares observation extras
(optic.extras; --extras, the server's ready file). --expert replays
the target episode's own actions instead of a policy and reports how far the replayed robot state drifts.

Usage: python -m optic.suite2.runner --data DATA/suite2 --cases FILE --output DIR
           (--port N --mode-id {0,1} [--extras READY] | --expert) [--mode M] [--group G] [--view V] [--repeat R]
           [--limit N] [--videos N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from optic.extras import scene_instruction

NATIVE_FPS = 10
LOGICAL_TO_NATIVE = {"M": "M", "N": "N", "P": "O"}
SUCCESS_CANDIES = 7
SPILL_CANDIES = 2


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class CandyScore:
    """Per-step candy bookkeeping of one rollout (inventory rows are cups A/B/C, columns where their candies are)."""

    def __init__(self, source: str, destination: str):
        self.source, self.destination = source, LOGICAL_TO_NATIVE[destination]
        self.target_step = self.first_spill = None
        self.first_poured_cup = None
        self.max_in_receiver = 0

    def observe(self, inventory: dict, step: int) -> bool:
        """Record one step; returns True once the selected cup reached the receiver (the rollout may stop)."""
        for cup, row in inventory.items():
            if sum(row.values()) != 9:
                raise ValueError(f"Cup {cup} does not account for its nine candies")
        lost = {cup: 9 - row[f"cup_{cup}"] for cup, row in inventory.items()}
        if self.first_poured_cup is None:
            poured = sorted(cup for cup, n in lost.items() if n >= SPILL_CANDIES)
            if poured:
                self.first_poured_cup = poured[0] if len(poured) == 1 else poured
        if self.first_spill is None and any(n >= SPILL_CANDIES for cup, n in lost.items() if cup != self.source):
            self.first_spill = step
        count = inventory[self.source][f"bin_{self.destination}"]
        self.max_in_receiver = max(self.max_in_receiver, count)
        if count >= SUCCESS_CANDIES and self.target_step is None:
            self.target_step = step
        return self.target_step is not None

    def result(self) -> dict:
        loose = self.target_step is not None
        strict = loose and (self.first_spill is None or self.first_spill > self.target_step)
        return {"success": strict, "success_loose": loose, "target_step": self.target_step,
                "other_cup_spill_step": self.first_spill, "first_poured_cup": self.first_poured_cup,
                "max_selected_in_receiver": self.max_in_receiver}


class Suite2Environment:
    """Restores a recorded Suite 2 start at 10 Hz; observations follow the dataset's camera convention."""

    def __init__(self, data: Path, *, max_native_steps: int, camera_size: int = 256, extras=None):
        from optic.libero import configure_libero_import
        configure_libero_import()
        from libero.libero.envs.env_wrapper import ControlEnv
        from optic.suite2.scene import env as scene
        self.data = data
        self.extras = extras  # optic.extras.ObservationExtras of the policy server, or None
        self._temporary = tempfile.TemporaryDirectory(prefix="optic-suite2-")
        bddl = Path(self._temporary.name) / "scene.bddl"
        bddl.write_text(scene.bddl_for_route("A", "M", "closer"))
        # The bootstrap only builds the robot, cameras and controller; reset() swaps in the recorded scene model.
        self.env = ControlEnv(bddl_file_name=str(bddl), source_slot="A", destination_slot="M", layout="closer",
                              robots=["Panda"], controller="OSC_POSE", initialization_noise=None,
                              use_object_obs=False, use_camera_obs=True, has_renderer=False,
                              has_offscreen_renderer=True, hard_reset=False, ignore_done=True,
                              horizon=max_native_steps + 1, camera_names=["agentview", "robot0_eye_in_hand"],
                              camera_heights=camera_size, camera_widths=camera_size, control_freq=NATIVE_FPS)
        if extras is not None and extras.adds_cameras:
            self.env.env.set_xml_processor(extras.scene_xml)  # every scene model reset() swaps in gets the cameras
        self.env.reset()

    def _initialization(self, episode: int) -> tuple[str, np.ndarray]:
        import pyarrow.parquet as pq
        import libero
        from optic.suite2 import reset
        records = pq.read_table(self.data / "sim/initial_states.parquet",
                                filters=[("episode_index", "=", episode)]).to_pylist()
        if len(records) != 1:
            raise ValueError(f"Expected one initial state for episode {episode}")
        record = records[0]
        xml_bytes = bytes(record["model_xml"])
        state = np.asarray(record["initial_sim_state"], dtype=np.float64)
        if sha256_bytes(xml_bytes) != record["model_xml_sha256"] or \
                sha256_bytes(state.tobytes()) != record["initial_sim_state_sha256"]:
            raise ValueError(f"Initial state digest differs: episode {episode}")
        package_root = Path(__file__).resolve().parents[1]
        xml, _ = reset.remap_model_assets(xml_bytes.decode(), package_root=package_root,
                                          libero_root=Path(next(iter(libero.__path__))), robosuite_root=None)
        return xml, state

    def reset(self, case: dict) -> dict:
        from optic.suite2 import reset
        xml, state = self._initialization(case["target_episode"])
        if sha256_bytes(state.tobytes()) != case["target_initial_sim_state_sha256"]:
            raise ValueError("The case's start differs from the initial state")
        raw = reset.restore(self.env, xml, state)
        if not self.env.env.initial_state_ok():
            raise ValueError("Restored start is not nine candies in each upright cup")
        if self.extras is not None:
            self.extras.start(self.env.sim)
        return self.observation(raw)

    def observation(self, raw: dict) -> dict:
        from optic.suite2.reset import robot_state
        return {"image": np.ascontiguousarray(raw["agentview_image"][::-1, ::-1]),
                "wrist_image": np.ascontiguousarray(raw["robot0_eye_in_hand_image"][::-1, ::-1]),
                "state": robot_state(raw)}

    def inventory(self) -> dict:
        return self.env.env.inventory()

    def step(self, action: np.ndarray) -> dict:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
            raise ValueError("Expected a finite native OSC action[7] within [-1, 1]")
        raw, _, _, _ = self.env.step(action)
        return self.observation(raw)

    def close(self) -> None:
        self.env.close()
        self._temporary.cleanup()


def read_parquet_columns(path: Path, columns: list[str]) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=columns)
    return {column: np.asarray(table.column(column).to_pylist(), dtype=np.float32) for column in columns}


def support_path(case: dict, data: Path, prefix: str = "support") -> Path:
    from optic.dataset import episode_path
    return episode_path(data, case[f"{prefix}_episode"], case[f"{prefix}_parquet_sha256"])


def run_case(environment: Suite2Environment, client, case: dict, data: Path, *, mode_id: int | None,
             video: Path | None) -> tuple[dict, np.ndarray, np.ndarray]:
    import cv2
    start = time.monotonic()
    budget = case["step_budget"]
    if client is not None:
        support = str(support_path(case, data))
        if "second_support_episode" in case:
            # Two-demonstration cases prompt both supports, the case's own first.
            support = [support, str(support_path(case, data, "second_support"))]
        extras = getattr(client, "extras", None)
        instruction = scene_instruction(data, case["target_episode"]) if extras and extras.instruction else None
        response = client.reset(support, mode_id, case["policy_seed"], instruction=instruction)
        if "trained_context_frames" in response and \
                response["trained_context_frames"] - response["support_encoded_frames"] < budget:
            raise ValueError("The policy's context cannot hold the support and the full rollout budget")
    else:
        response = {"expert": True}
        from optic.dataset import episode_path
        recorded = read_parquet_columns(episode_path(data, case["target_episode"]), ["actions", "state"])
        budget = min(budget, len(recorded["actions"]))
    observation = environment.reset(case)
    score = CandyScore(case["task_tuple"][2], case["task_tuple"][3])
    score.observe(environment.inventory(), 0)
    writer = None
    if video is not None:
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), NATIVE_FPS, (512, 256))
    states, actions = [], []
    try:
        for step in range(budget):
            if writer is not None:
                frame = np.concatenate([observation["image"], observation["wrist_image"]], axis=1)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            states.append(np.asarray(observation["state"], dtype=np.float32).copy())
            if client is not None:
                action = np.clip(client.predict(observation)[0], -1.0, 1.0)  # the first row, clipped once
            else:
                action = np.clip(recorded["actions"][step], -1.0, 1.0)
            actions.append(action.copy())
            observation = environment.step(action)
            if client is not None:
                client.record_executed_action(action)
            if score.observe(environment.inventory(), step + 1):
                break
    finally:
        if writer is not None:
            writer.release()
    states = np.asarray(states)
    result = {"evaluation_job_id": case["evaluation_job_id"], "group": case["group"], "mode": case["mode"],
              "task_tuple": case["task_tuple"], "repeat_index": case["repeat_index"], "mode_id": mode_id,
              "target_episode": case["target_episode"], "support_episode": case["support_episode"],
              **{key: case[key] for key in ("view", "second_support_episode") if key in case},
              **score.result(), "steps": len(actions), "max_steps": case["step_budget"],
              "policy_seed": case["policy_seed"], "policy": {k: v for k, v in response.items() if k != "status"},
              "wall_seconds": round(time.monotonic() - start, 1)}
    if client is None:
        compared = min(len(states), len(recorded["state"]))
        result["replay_state_max_abs_error"] = float(np.max(np.abs(states[:compared] - recorded["state"][:compared])))
    return result, states, np.asarray(actions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="the dataset's suite2 directory (DATA/suite2)")
    parser.add_argument("--cases", type=Path, required=True, help="benchmarks/suite2/cases.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--mode-id", type=int, choices=(0, 1), help="the token of the model's rule for this view")
    parser.add_argument("--extras", type=Path, help="the policy server's ready file, if it declares observation extras")
    parser.add_argument("--expert", action="store_true", help="replay the target episode's actions, no policy")
    parser.add_argument("--mode", choices=("object_follow", "spatial_follow", "perfect_match"))
    parser.add_argument("--group", choices=("seen", "unseen", "reserved"))
    parser.add_argument("--view", choices=("share_object", "share_location"),
                        help="two-demonstration cases (cases_two_demo.jsonl) of one sharing view")
    parser.add_argument("--repeat", type=int, choices=range(10))
    parser.add_argument("--limit", type=int, help="first N selected cases (engineering checks)")
    parser.add_argument("--videos", type=int, default=0, help="record the first N selected cases")
    args = parser.parse_args()
    if args.expert == (args.port is not None) or (args.port is not None and args.mode_id is None):
        parser.error("Give --port and --mode-id for a policy, or --expert")
    if args.expert and args.extras:
        parser.error("--extras needs a policy server")
    if args.output.exists():
        raise FileExistsError("Preserve previous evaluations; choose a new directory")
    from optic.extras import ObservationExtras
    extras = ObservationExtras.from_ready_file(args.extras) if args.extras else None
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    cases = [c for c in cases if args.mode in (None, c["mode"]) and args.group in (None, c["group"])
             and args.view in (None, c.get("view"))
             and args.repeat in (None, c["repeat_index"])][:args.limit]
    if args.expert:
        # One replay per start: the three modes of a switch group share it.
        cases = list({c["target_episode"]: c for c in cases}.values())
    from optic.libero import ensure_libero_config
    from optic.policy import PolicyClient
    ensure_libero_config()
    args.output.mkdir(parents=True)
    client = None if args.expert else PolicyClient("127.0.0.1", args.port, extras=extras)
    environment = Suite2Environment(args.data, max_native_steps=max(c["step_budget"] for c in cases), extras=extras)
    results = []
    try:
        for index, case in enumerate(cases):
            tag = case["evaluation_job_id"].split(":", 1)[1].replace(":", "-")
            video = args.output / f"{tag}.mp4" if index < args.videos else None
            result, states, actions = run_case(environment, client, case, args.data, mode_id=args.mode_id, video=video)
            np.savez_compressed(args.output / f"{tag}.npz", states=states, actions=actions)
            with (args.output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            results.append(result)
            print(json.dumps({k: result.get(k) for k in ("evaluation_job_id", "success", "success_loose",
                                                         "first_poured_cup", "replay_state_max_abs_error")}), flush=True)
    finally:
        if extras is not None:
            extras.close()
        environment.close()
        if client is not None:
            client.close()
    summary = {"cases": len(results), "success": sum(r["success"] for r in results),
               "success_loose": sum(r["success_loose"] for r in results), "by_cell": {}}
    for r in results:
        cell = summary["by_cell"].setdefault(f"{r['mode']}/{r['group']}",
                                             {"success": 0, "success_loose": 0, "trials": 0, "first_poured_cup": {}})
        cell["success"] += r["success"]
        cell["success_loose"] += r["success_loose"]
        cell["trials"] += 1
        first = r["first_poured_cup"]
        kind = "none" if first is None else "several" if isinstance(first, list) else \
            "selected" if first == r["task_tuple"][2] else "other"
        cell["first_poured_cup"][kind] = cell["first_poured_cup"].get(kind, 0) + 1
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
