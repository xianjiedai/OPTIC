"""ContextFlow policy server for OPTIC's evaluation (Suites 1, 2 and 3 at 10 Hz), framed JSON on 127.0.0.1.

Protocol (src/optic/policy.py), 4-byte big-endian length + UTF-8 JSON per message:
  {"operation": "reset", "support_path", "mode_id", "seed", "stride": 1[, "instruction"]}
      reads the support with the training code (8 frames and 128 state/action steps, evenly spaced over the whole
      support), sets the text and seeds the flow-matching noise with the case's policy seed
  {"operation": "predict", "observation": {"state": [8], "images_png_base64": {"image", "wrist_image"}}}
      -> {"actions": [[7], ...]}: the remaining rows of the current 50-step plan, first row = this step's action
  {"operation": "record", "action": [7]} -> nothing to do (the plan is open loop between two plans)
The server plans every --replan steps (default: 20 in Suite 1, 10 in Suites 2 and 3, the paper's settings) and steps
through the cached plan in between. mode_id is recorded and not used: ContextFlow has no mode input.

Text: --text fixed gives the model "do the same as the demonstration" in every case. --text description gives it the
target scene's instruction, which the evaluator sends with every reset when the ready file asks for it
({"port", "extras": {"instruction": true}}). Use the text the model was trained with (--run reads it from the run).

The policy is built by ContextFlow's own ``create_trained_policy_incontext`` with the normalization statistics stored
in the checkpoint. Images arrive as the runner sends them (already in the policy orientation) and are converted to
float the way LeRobot hands images to training, so ``contextflow_optic.check`` can require bit-identical inputs.
The server serves one runner connection and exits when the runner disconnects (optic.evaluate starts one server for
each chunk of cases). It compiles the model once before writing the ready file.

--empty-context evaluates the model with an empty context: the support is not read, the demonstration slots hold
zeros of the usual shapes (8 frames, 128 state and action steps) and, after the input transforms, every
demonstration mask (each camera's frames, the state steps, the action steps) is False. Masked demonstration tokens
take no position and no attention weight, so the plan does not depend on the placeholder. A context of length 0
cannot be fed as such: ContextFlow's image resize and image encoder fail on 0 frames. The text follows --text as usual.
Model code and weights are unchanged.

Usage: python -m contextflow_optic.policy_server (--run RUN | --checkpoint CKPT --suite N --text T) --ready READY.json
           [--replan K] [--port 0] [--dtype float32] [--empty-context]
--run RUN: a training run directory of contextflow_optic.train (its receipt and its last checkpoint).
"""
from __future__ import annotations

import argparse
import base64
import functools
import io
import json
import logging
import os
import re
import socket
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

from contextflow_optic import suites, train_config

EXTRAS = {"instruction": True}


def decode_png(text: str) -> np.ndarray:
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(text)))
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def image_like_training(image: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float32 CHW in [0, 1]: what LeRobot hands the training transforms."""
    return np.ascontiguousarray(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0))


def build_observation(image: np.ndarray, wrist_image: np.ndarray, state, text: str, demo: dict) -> dict:
    """The policy input of one step, shaped like a training sample before its transforms."""
    return {
        "image": image_like_training(image),
        "wrist_image": image_like_training(wrist_image),
        "state": np.asarray(state, dtype=np.float32),
        "prompt": text,
        **demo,
    }


def empty_demo(sample_frames: int, sample_actions: int) -> dict:
    """Demonstration fields without a support (the keys, shapes and dtypes of SupportReader.demo), all zero."""
    image = np.zeros((sample_frames, 256, 256, 3), dtype=np.uint8)
    return {"dem_prompt_images": {"image": image, "wrist_image": image.copy()},
            "dem_prompt_states": np.zeros((sample_actions, 8), dtype=np.float32),
            "dem_prompt_actions": np.zeros((sample_actions, 7), dtype=np.float32),
            "selected_episode": np.array([-1], dtype=np.int32)}


def mask_demo(inputs: dict) -> dict:
    """Every demonstration mask of a transformed sample False: each camera's frames, all states, all actions."""
    inputs["dem_prompt_images_mask"] = {key: np.zeros_like(value, dtype=bool)
                                        for key, value in inputs["dem_prompt_images_mask"].items()}
    for key in ("dem_prompt_all_states_mask", "dem_prompt_all_actions_mask"):
        inputs[key] = np.zeros_like(inputs[key], dtype=bool)
    return inputs


def install_empty_context(policy) -> None:
    """Apply mask_demo after the policy's input transforms (before batching and the model)."""
    transform = policy._input_transform
    policy._input_transform = lambda data: mask_demo(transform(data))


def policy_repack(config):
    """OPTIC keys -> ContextFlow keys. create_trained_policy_incontext applies only the repack it is given."""
    return config.data.create_policy(config.assets_dirs, config.model).repack_transforms


class SupportReader:
    """Support fields of an episode parquet of an OPTIC dataset, built by OpticPairedDataset.support_demo."""

    def __init__(self, sample_frames: int, sample_actions: int, horizon: int):
        self.kwargs = {"num_sample_frames": sample_frames, "num_sample_actions": sample_actions,
                       "action_horizon": horizon}

    @staticmethod
    def locate(support_path: str) -> tuple[Path, int]:
        """(dataset root, episode) of DATA/suiteN/data/chunk-XXX/episode_NNNNNN.parquet."""
        path = Path(support_path).resolve()
        match = re.fullmatch(r"episode_(\d+)\.parquet", path.name)
        root = path.parents[2]
        if not match or path.parent.parent.name != "data" or not (root / "meta/info.json").exists():
            raise ValueError(f"{support_path} is not an episode parquet of a LeRobot dataset")
        return root, int(match.group(1))

    @functools.lru_cache(maxsize=64)  # noqa: B019 - one reader per server process
    def demo(self, root: Path, episode: int) -> dict:
        from contextflow_optic.dataset import OpticPairedDataset

        dataset = OpticPairedDataset(root, episodes=[episode], **self.kwargs)
        return dataset.support_demo(episode)


def run_checkpoint(run: Path) -> tuple[dict, Path]:
    """The receipt of a training run and its last checkpoint (checkpoints/<config>/<exp>/<step>)."""
    receipt = json.loads((run / "receipt.json").read_text())
    directory = run / "checkpoints" / receipt["config_name"] / receipt["exp_name"]
    steps = sorted((p for p in directory.glob("*") if p.name.isdigit() and (p / "params").exists()),
                   key=lambda p: int(p.name))
    if not steps:
        raise FileNotFoundError(f"no checkpoint in {directory}")
    return receipt, steps[-1]


class Server:
    def __init__(self, checkpoint: Path, suite: int, model: str, text: str, replan: int, dtype: str,
                 empty_context: bool = False):
        from openpi.policies import policy_config

        from contextflow_optic import norm_stats

        if text not in suites.TEXTS:
            raise ValueError(f"text must be one of {suites.TEXTS}")
        self.config = train_config.make(suite=suite, model=model, text=text, data_dir=None,
                                        run_dir=Path("/tmp/contextflow_optic_serve"), exp_name="serve")
        self.policy = policy_config.create_trained_policy_incontext(
            self.config, checkpoint, repack_transforms=policy_repack(self.config), inference_dtype=dtype,
            norm_stats=norm_stats.load_from_checkpoint(checkpoint))
        self.reader = SupportReader(self.config.data.sample_frames, self.config.data.sample_actions,
                                    self.config.model.action_horizon)
        self.text_mode, self.replan, self.empty_context = text, replan, bool(empty_context)
        if self.empty_context:
            install_empty_context(self.policy)
        self.identity = {"model": "contextflow", "checkpoint": str(Path(checkpoint).resolve()), "text": text,
                         "replan_steps": replan, "dtype": dtype, "empty_context": self.empty_context}
        self.demo = self.text = self.chunk = None
        self.step = 0

    def warm_up(self) -> None:
        """Compile the model once (zero inputs); every reset seeds the policy afresh."""
        frames, steps = self.config.data.sample_frames, self.config.data.sample_actions
        demo = {"dem_prompt_images": {"image": np.zeros((frames, 256, 256, 3), np.uint8),
                                      "wrist_image": np.zeros((frames, 256, 256, 3), np.uint8)},
                "dem_prompt_states": np.zeros((steps, 8), np.float32),
                "dem_prompt_actions": np.zeros((steps, 7), np.float32),
                "selected_episode": np.zeros(1, np.int32)}
        image = np.zeros((256, 256, 3), np.uint8)
        self.policy.infer(build_observation(image, image, np.zeros(8, np.float32), suites.FIXED_TEXT, demo))

    def reset(self, request: dict) -> dict:
        import jax

        if self.text_mode == "description":
            if not request.get("instruction"):
                raise ValueError("this model needs the target's instruction with every reset; run an evaluator "
                                 "that sends it when the ready file asks for extras.instruction")
            text = request["instruction"]
        else:
            text = suites.FIXED_TEXT
        if self.empty_context:  # the support named by the case is not read
            episode, self.demo = None, empty_demo(self.reader.kwargs["num_sample_frames"],
                                                  self.reader.kwargs["num_sample_actions"])
        else:
            support = request["support_path"]
            if not isinstance(support, str):
                raise ValueError("ContextFlow takes one support; two-demonstration cases are not supported")
            root, episode = self.reader.locate(support)
            self.demo = self.reader.demo(root, episode)
        self.text = text
        self.policy._rng = jax.random.key(int(request["seed"]))  # per-case flow-matching noise
        self.chunk, self.step = None, 0
        return {**self.identity, "support_episode": episode, "instruction": text}

    def observation(self, request: dict) -> dict:
        images = request["observation"]["images_png_base64"]
        return build_observation(decode_png(images["image"]), decode_png(images["wrist_image"]),
                                 request["observation"]["state"], self.text, self.demo)

    def predict(self, request: dict) -> dict:
        if self.demo is None:
            raise RuntimeError("predict before reset")
        offset = self.step % self.replan
        if self.chunk is None or offset == 0:
            self.chunk = np.asarray(self.policy.infer(self.observation(request))["actions"], dtype=np.float32)
        self.step += 1
        return {"actions": self.chunk[offset:, :7].tolist()}

    def handle(self, request: dict) -> dict:
        operation = request.get("operation")
        if operation == "reset":
            return self.reset(request)
        if operation == "predict":
            return self.predict(request)
        if operation == "record":
            return {}
        raise ValueError(f"unknown operation {operation!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="training run directory of contextflow_optic.train")
    parser.add_argument("--checkpoint", type=Path, help=".../<step> directory with params/ and assets/")
    parser.add_argument("--suite", type=int, choices=suites.SUITES, help="with --checkpoint")
    parser.add_argument("--model", choices=suites.MODELS, default="match", help="with --checkpoint (a label)")
    parser.add_argument("--text", choices=suites.TEXTS, help="with --checkpoint: the text the model was trained with")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--replan", type=int, help="steps between plans (default: 20 in Suite 1, 10 otherwise)")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--empty-context", action="store_true",
                        help="empty context: the support is not read and every demonstration mask is False")
    args = parser.parse_args()
    if (args.run is None) == (args.checkpoint is None):
        parser.error("give --run RUN or --checkpoint CKPT")
    if args.run is not None:
        receipt, checkpoint = run_checkpoint(args.run)
        suite, model, text = receipt["suite"], receipt["model"], receipt["text"]
    else:
        if args.suite is None or args.text is None:
            parser.error("--checkpoint needs --suite and --text")
        checkpoint, suite, model, text = args.checkpoint, args.suite, args.model, args.text
    if args.ready.exists():
        raise FileExistsError("A new server needs a new readiness record")
    from optic.policy import receive_json, send_json

    logging.basicConfig(level=logging.INFO)
    server = Server(checkpoint, suite, model, text, args.replan or suites.REPLAN[suite], args.dtype,
                    empty_context=args.empty_context)
    started = time.time()
    server.warm_up()
    print(json.dumps({"compiled_seconds": round(time.time() - started, 1)}), flush=True)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
        listener.listen(1)
        ready = {"pid": os.getpid(), "port": listener.getsockname()[1], **server.identity}
        if text == "description":
            ready["extras"] = EXTRAS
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
                try:
                    send_json(connection, {"status": "ok", **server.handle(request)})
                except Exception as error:  # report to the runner, then stop serving
                    logging.exception("request failed")
                    send_json(connection, {"status": "error", "error": f"{type(error).__name__}: {error}"})
                    break
            print(json.dumps({"status": "disconnected", "seconds": round(time.time() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
