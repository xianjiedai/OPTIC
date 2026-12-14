"""Suite 1 runner: closed-loop evaluation of the benchmark cases at 10 Hz.

Each case of benchmarks/suite1/cases.jsonl names a Test target state (a scene model of the dataset's sim/scenes/
and its exact pre-action reset in sim/resets/), a support episode, a policy seed, a perturbation seed and a 326-step
budget at 10 Hz. The runner restores the reset exactly, applies the
case's small seeded perturbation (objects +-2 mm and +-2 degrees, arm joints +-0.005 rad) and lets the scene settle
for 5 steps with the arm holding still, then steps one bounded OSC action per step. An object is
placed when it meets the loose placement rule:
  horizontal distance from the object to the basket centre (0, 0.26) <= 0.10 m
  basket body z - 0.03 <= object z <= 0.18 m
  basket drift from its home position <= 0.06 m
  gripper open: mean |gripper qpos| >= 0.025
The first placed object decides (success): it must be the target alone. A rollout whose first placed object is
another one, or several at once, fails; it continues so that the loose rule (the target is placed at any step,
success_loose) is reported for reference. A rollout stops once the target is placed or the budget is spent.

The policy is reached through the policy-server protocol (optic.policy), with the two 256x256 cameras and the 8-D
state as its only inputs, unless its server declares observation extras (optic.extras; --extras, the server's ready
file). --expert replays the target's own recorded actions
instead of a policy (physics and perturbation checks); with --no-perturbation it also reports how far the replayed
robot state drifts from the recorded one.

The support parquet must match the case's digest. A two-demonstration case (benchmarks/suite1/cases_two_demo.jsonl)
prompts its second support after the first.

Usage: python -m optic.suite1.runner --data DATA/suite1 --cases FILE --output DIR
           (--port N --mode-id {0,1} [--extras READY] | --expert) [--view V] [--tier T] [--repeat R] [--limit N]
           [--videos N] [--no-perturbation] [--compiler-attributes ATTRS]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

from optic.extras import scene_instruction

NATIVE_FPS = 10
BASKET_BODY = "basket_1_main"
BASKET_HOME = np.array([0.0, 0.26, 0.035])
SETTLE_NATIVE_STEPS = 5
PERTURBATION = {"object_xy_m": 0.002, "object_yaw_deg": 2.0, "arm_joint_rad": 0.005}
FILE_ATTRIBUTES = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")
ARM_JOINTS = tuple(f"robot0_joint{k}" for k in range(1, 8))
# The demonstrations were recorded with robosuite's base.xml <compiler> attributes, which the dataset's scene models do
# not carry; the runner adds them back (without them, e.g., object and basket masses differ).
COLLECTION_COMPILER = "inertiagrouprange=0 0;autolimits=true"

BOOTSTRAP_BDDL = """(define (problem LIBERO_Floor_Manipulation)
  (:domain robosuite)
  (:language do the same as the demonstration)
    (:regions
      (bin_region
          (:target floor)
          (:ranges ((-0.01 0.25 0.01 0.27))
          )
      )
      (contain_region (:target basket_1))
    )
  (:fixtures floor - floor)
  (:objects
    basket_1 - basket
  )
  (:obj_of_interest
    basket_1
  )
  (:init
    (On basket_1 floor_bin_region)
  )
  (:goal
    (And (In basket_1 basket_1_contain_region))
  )
)
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def portable_xml(path: Path, data: Path, compiler_attributes: dict[str, str]) -> str:
    """Point every asset of a dataset scene model at its absolute path inside the downloaded collection."""
    root = ET.fromstring(path.read_bytes())
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
        root.remove(compiler)
        root.insert(0, compiler)
    for key in ("meshdir", "texturedir"):
        if compiler.get(key):
            raise ValueError(f"{path}: portable models must not set {key}")
    for element in root.iter():
        for attribute in FILE_ATTRIBUTES:
            value = element.get(attribute)
            if not value:
                continue
            candidates = [data / value, path.parent / value]
            resolved = next((c.resolve() for c in candidates if c.is_file()), None)
            if resolved is None or not resolved.is_relative_to(data.resolve()):
                raise FileNotFoundError(f"{path}: asset {value} is not inside the collection")
            element.set(attribute, str(resolved))
    for key, value in compiler_attributes.items():
        compiler.set(key, value)
    return ET.tostring(root, encoding="unicode")


def free_bodies(model) -> dict[str, int]:
    """Bodies with a free joint: the basket and the scene objects (body name -> qpos address)."""
    result = {}
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) == 0:  # mjJNT_FREE
            result[model.body_id2name(int(model.jnt_bodyid[joint]))] = int(model.jnt_qposadr[joint])
    return result


def resolve_objects(names: list[str], instances: list[str]) -> dict[str, str]:
    """Each object's body is named <instance id>_main; every scene instance must have one."""
    result = {instance: f"{instance}_main" for instance in instances}
    missing = [body for body in result.values() if body not in names]
    if missing or len(names) != len(instances):
        raise ValueError(f"Scene objects {sorted(names)} differ from the case's instances {instances}")
    return result


def first_placed_class(first: str | list[str] | None, case: dict) -> str | None:
    """How the first placed object of a rollout relates to the case: target (the only success), the object at the
    support's slot, several objects at once, another object, or nothing placed (None)."""
    if first is None:
        return None
    if isinstance(first, list):
        return "several"
    if first == case["target_instance"]:
        return "target"
    if first == case["location_rule_answer"]:
        return "location_rule"
    if first == case.get("second_location_rule_answer"):
        return "second_location_rule"
    # Two-demonstration cases: the object a support picks (share_location supports pick other objects of the scene).
    if first == case.get("support_object_answer"):
        return "support_object"
    return "second_support_object" if first == case.get("second_support_object_answer") else "other"


def support_path(case: dict, data: Path, prefix: str = "support") -> Path:
    """The support parquet of a case, checked against its digest; prefix "second_support" gives the second support of
    a two-demonstration case."""
    from optic.dataset import episode_path
    return episode_path(data, case[f"{prefix}_episode"], case[f"{prefix}_parquet_sha256"])


def yaw_quaternion(quaternion: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a MuJoCo (w, x, y, z) orientation by angle radians about the world z axis."""
    half = angle / 2
    w1, z1 = np.cos(half), np.sin(half)
    w, x, y, z = quaternion
    result = np.array([w1 * w - z1 * z, w1 * x - z1 * y, w1 * y + z1 * x, w1 * z + z1 * w])
    return result / np.linalg.norm(result)


class Suite1Environment:
    """Restores a Test target state at native 10 Hz; observations follow the dataset's camera convention."""

    def __init__(self, *, max_native_steps: int, compiler_attributes: dict[str, str], camera_size: int = 256,
                 extras=None):
        from optic.libero import configure_libero_import
        configure_libero_import()
        from libero.libero.envs.env_wrapper import ControlEnv
        self.compiler_attributes = compiler_attributes
        self.extras = extras  # optic.extras.ObservationExtras of the policy server, or None
        self._temporary = tempfile.TemporaryDirectory(prefix="optic-suite1-")
        bddl = Path(self._temporary.name) / "bootstrap.bddl"
        bddl.write_text(BOOTSTRAP_BDDL)
        # The bootstrap only builds the robot, cameras and controller; reset() swaps in the recorded scene model.
        # use_object_obs stays on: the pinned LIBERO's _setup_observables fails without it.
        self.env = ControlEnv(bddl_file_name=str(bddl), robots=["Panda"], use_camera_obs=True, use_object_obs=True,
                              has_renderer=False, has_offscreen_renderer=True,
                              camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=camera_size,
                              camera_widths=camera_size, control_freq=NATIVE_FPS, hard_reset=False,
                              horizon=max_native_steps + SETTLE_NATIVE_STEPS + 1, ignore_done=True)
        if extras is not None and extras.adds_cameras:
            self.env.env.set_xml_processor(extras.scene_xml)  # every scene model reset() swaps in gets the cameras
        self.env.reset()

    def _refresh_controller(self) -> None:
        for robot in self.env.env.robots:
            robot.controller.update(force=True)
            robot.controller.reset_goal()

    def reset(self, case: dict, data: Path, *, perturb: bool) -> tuple[dict, dict]:
        model_path = data / "sim/scenes" / f"{case['scene_id']}.xml"
        if sha256_bytes(model_path.read_bytes()) != case["scene_model_sha256"]:
            raise ValueError(f"Scene model digest differs: {model_path}")
        reset_bytes = (data / case["reset"]).read_bytes()
        state = np.load(data / case["reset"], allow_pickle=False).astype(np.float64)
        if case["reset_sha256"] not in (sha256_bytes(reset_bytes), sha256_bytes(state.astype("<f8").tobytes())):
            raise ValueError(f"Reset digest differs: {case['reset']}")
        self.env.reset_from_xml_string(portable_xml(model_path, data, self.compiler_attributes))
        sim = self.env.sim
        if len(state) != 1 + sim.model.nq + sim.model.nv + sim.model.na:
            raise ValueError("Recorded reset width differs from the compiled scene model")
        self.env.set_init_state(state.copy())
        self._refresh_controller()
        if not np.array_equal(np.asarray(self.env.get_sim_state(), dtype=np.float64), state):
            raise ValueError("Exact reset failed")
        bodies = free_bodies(sim.model)
        if BASKET_BODY not in bodies:
            raise ValueError(f"No {BASKET_BODY} in the scene model")
        self.objects = resolve_objects([name for name in bodies if name != BASKET_BODY], case["scene_objects_by_slot"])
        self.target = self.objects[case["target_instance"]]
        receipt = {"perturbed": perturb, "seed": case["perturbation_seed"]}
        if perturb:
            receipt.update(self._perturb(case["perturbation_seed"], bodies))
        raw = self.env.env._get_observations(force_update=True)
        for _ in range(SETTLE_NATIVE_STEPS if perturb else 0):
            raw, _, _, _ = self.env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        receipt["settle_native_steps"] = SETTLE_NATIVE_STEPS if perturb else 0
        placed = self.placed()
        if placed:
            raise ValueError(f"Objects already meet the success rule before the first action: {placed}")
        if self.extras is not None:
            self.extras.start(self.env.sim)
        return self.observation(raw), receipt

    def _perturb(self, seed: int, bodies: dict[str, int]) -> dict:
        sim = self.env.sim
        rng = np.random.default_rng(seed)
        qpos = sim.data.qpos
        moved = {}
        for name in sorted(self.objects.values()):
            address = bodies[name]
            dx, dy = rng.uniform(-PERTURBATION["object_xy_m"], PERTURBATION["object_xy_m"], size=2)
            yaw = np.deg2rad(rng.uniform(-PERTURBATION["object_yaw_deg"], PERTURBATION["object_yaw_deg"]))
            qpos[address] += dx
            qpos[address + 1] += dy
            qpos[address + 3:address + 7] = yaw_quaternion(np.array(qpos[address + 3:address + 7]), yaw)
            moved[name] = {"dx_m": float(dx), "dy_m": float(dy), "yaw_deg": float(np.rad2deg(yaw))}
        joints = {}
        for name in ARM_JOINTS:
            address = int(sim.model.jnt_qposadr[sim.model.joint_name2id(name)])
            delta = rng.uniform(-PERTURBATION["arm_joint_rad"], PERTURBATION["arm_joint_rad"])
            qpos[address] += delta
            joints[name] = float(delta)
        sim.data.qvel[:] = 0
        sim.forward()
        self._refresh_controller()
        return {"objects": moved, "arm_joints_rad": joints}

    def observation(self, raw: dict) -> dict:
        from optic.policy import observation_state
        return {"image": np.ascontiguousarray(raw["agentview_image"][::-1, ::-1]),
                "wrist_image": np.ascontiguousarray(raw["robot0_eye_in_hand_image"][::-1, ::-1]),
                "state": observation_state(raw)}

    def _position(self, body: str) -> np.ndarray:
        return self.env.sim.data.body_xpos[self.env.sim.model.body_name2id(body)].copy()

    def placed(self) -> list[str]:
        """Scene instances that meet the loose placement rule now."""
        basket = self._position(BASKET_BODY)
        gripper = self.env.sim.data.qpos[[self.env.sim.model.jnt_qposadr[self.env.sim.model.joint_name2id(name)]
                                          for name in ("gripper0_finger_joint1", "gripper0_finger_joint2")]]
        if np.linalg.norm(basket[:2] - BASKET_HOME[:2]) > 0.06 or float(np.mean(np.abs(gripper))) < 0.025:
            return []
        result = []
        for instance, body in self.objects.items():
            position = self._position(body)
            if np.linalg.norm(position[:2] - BASKET_HOME[:2]) <= 0.10 and basket[2] - 0.03 <= position[2] <= 0.18:
                result.append(instance)
        return result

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


def run_case(environment: Suite1Environment, client, case: dict, data: Path, *, mode_id: int | None, perturb: bool,
             video: Path | None) -> tuple[dict, np.ndarray, np.ndarray]:
    import cv2
    start = time.monotonic()
    budget = case["max_native_steps"]
    budget_truncated = False
    if client is not None:
        support = support_path(case, data)
        extras = getattr(client, "extras", None)
        instruction = scene_instruction(data, case["target_episode"]) if extras and extras.instruction else None
        if "second_support_episode" in case:
            # Two-demonstration cases prompt both supports in order, the case's first support first.
            second = support_path(case, data, "second_support")
            response = client.reset([str(support), str(second)], mode_id, case["policy_seed"], instruction=instruction)
        else:
            response = client.reset(str(support), mode_id, case["policy_seed"], instruction=instruction)
        if "trained_context_frames" in response:
            # A support too long for the full budget keeps it and gets the steps the context still holds
            # (context 512, a 204-frame support: 308 steps); every other case keeps its budget.
            room = response["trained_context_frames"] - response["support_encoded_frames"]
            if room < 1:
                raise ValueError("The policy's context cannot hold the support")
            if room < budget:
                budget, budget_truncated = room, True
    else:
        response = {"expert": True}
        from optic.dataset import episode_path
        recorded = read_parquet_columns(episode_path(data, case["target_episode"]), ["actions", "state"])
        budget = min(budget, len(recorded["actions"]))
    observation, receipt = environment.reset(case, data, perturb=perturb)
    writer = None
    if video is not None:
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), NATIVE_FPS, (512, 256))
    target_step = first_placed = None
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
            placed = environment.placed()
            if placed and first_placed is None:
                first_placed = {"instance": placed[0] if len(placed) == 1 else sorted(placed), "step": step + 1}
            if case["target_instance"] in placed:
                target_step = step + 1
                break
    finally:
        if writer is not None:
            writer.release()
    states = np.asarray(states)
    first = None if first_placed is None else first_placed["instance"]
    result = {"evaluation_job_id": case["evaluation_job_id"], "view": case["view"], "tier": case["tier"],
              "repeat_index": case["repeat_index"], "mode_id": mode_id, "target_episode": case["target_episode"],
              "support_episode": case["support_episode"], "target_instance": case["target_instance"],
              **({"second_support_episode": case["second_support_episode"]} if "second_support_episode" in case else {}),
              "success": first == case["target_instance"], "success_loose": target_step is not None,
              "target_placed_step": target_step,
              "first_placed": first, "first_placed_step": None if first_placed is None else first_placed["step"],
              "first_placed_class": first_placed_class(first, case),
              "steps": len(actions), "max_steps": case["max_native_steps"], "policy_seed": case["policy_seed"],
              "budget_steps": budget, "budget_truncated": budget_truncated,
              "perturbation": receipt, "target_body": environment.target,
              "policy": {k: v for k, v in response.items() if k != "status"},
              "wall_seconds": round(time.monotonic() - start, 1)}
    if client is None and not perturb:
        compared = min(len(states), len(recorded["state"]))
        result["replay_state_max_abs_error"] = float(np.max(np.abs(states[:compared] - recorded["state"][:compared])))
    return result, states, np.asarray(actions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="the dataset's suite1 directory (DATA/suite1)")
    parser.add_argument("--cases", type=Path, required=True, help="benchmarks/suite1/cases.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--mode-id", type=int, choices=(0, 1), help="the token of the model's rule for this view")
    parser.add_argument("--extras", type=Path, help="the policy server's ready file, if it declares observation extras")
    parser.add_argument("--expert", action="store_true", help="replay the target's recorded actions, no policy")
    parser.add_argument("--view", choices=("match", "object", "location", "share_object", "share_location"))
    parser.add_argument("--tier", choices=("A", "B", "C"))
    parser.add_argument("--repeat", type=int, choices=range(12))
    parser.add_argument("--limit", type=int, help="first N selected cases (engineering checks)")
    parser.add_argument("--videos", type=int, default=0, help="record the first N selected cases")
    parser.add_argument("--no-perturbation", action="store_true", help="engineering checks only, not a benchmark run")
    parser.add_argument("--compiler-attributes", default=COLLECTION_COMPILER,
                        help="<compiler> attributes added to the dataset models (default: those the collection "
                             "compiled with; pass an empty string only for physics checks)")
    args = parser.parse_args()
    if args.expert == (args.port is not None) or (args.port is not None and args.mode_id is None):
        parser.error("Give --port and --mode-id for a policy, or --expert")
    if args.expert and args.extras:
        parser.error("--extras needs a policy server")
    if args.output.exists():
        raise FileExistsError("Preserve previous evaluations; choose a new directory")
    from optic.extras import ObservationExtras
    extras = ObservationExtras.from_ready_file(args.extras) if args.extras else None
    compiler = dict(item.split("=", 1) for item in args.compiler_attributes.split(";") if item)
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    cases = [c for c in cases if args.view in (None, c["view"]) and args.tier in (None, c["tier"])
             and args.repeat in (None, c["repeat_index"])][:args.limit]
    if args.expert:
        # One replay per perturbed start: the views of a state share their starts.
        cases = list({(c["target_episode"], c["repeat_index"]): c for c in cases}.values())
    from optic.libero import ensure_libero_config
    from optic.policy import PolicyClient
    ensure_libero_config()
    args.output.mkdir(parents=True)
    client = None if args.expert else PolicyClient("127.0.0.1", args.port, extras=extras)
    environment = Suite1Environment(max_native_steps=max(c["max_native_steps"] for c in cases),
                                            compiler_attributes=compiler, extras=extras)
    results = []
    try:
        for index, case in enumerate(cases):
            tag = case["evaluation_job_id"].split(":", 1)[1].replace(":", "-")
            video = args.output / f"{tag}.mp4" if index < args.videos else None
            result, states, actions = run_case(environment, client, case, args.data, mode_id=args.mode_id,
                                               perturb=not args.no_perturbation, video=video)
            result["compiler_attributes"] = compiler
            np.savez_compressed(args.output / f"{tag}.npz", states=states, actions=actions)
            with (args.output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            results.append(result)
            print(json.dumps({k: result.get(k) for k in ("evaluation_job_id", "success", "first_placed",
                                                         "replay_state_max_abs_error")}), flush=True)
    finally:
        if extras is not None:
            extras.close()
        environment.close()
        if client is not None:
            client.close()
    summary = {"cases": len(results), "success": sum(r["success"] for r in results),
               "success_loose": sum(r["success_loose"] for r in results), "by_cell": {}}
    for r in results:
        cell = summary["by_cell"].setdefault(f"{r['view']}/{r['tier']}",
                                             {"success": 0, "success_loose": 0, "trials": 0, "first_placed": {}})
        cell["success"] += r["success"]
        cell["success_loose"] += r["success_loose"]
        cell["trials"] += 1
        kind = r["first_placed_class"] or "none"
        cell["first_placed"][kind] = cell["first_placed"].get(kind, 0) + 1
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
