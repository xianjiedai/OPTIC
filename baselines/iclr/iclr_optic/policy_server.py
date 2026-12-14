"""Single-client ICLR policy server for OPTIC Suites 1, 2 and 3 (the ICRT server plus the visual trace).

Speaks the same framed-JSON reset/predict/record protocol as icrt_optic._evaluation.policy_server, so OPTIC's
runners (optic.evaluate) drive it unchanged. Differences:
  reset    the support's trace labels are computed from its recorded eef track with the camera frozen in the
           checkpoint binding, and fill the cache with the support's (state, trace, action) tokens
  predict  ICLR's two-pass step: predict the trace with a zero trace token, re-encode with the predicted trace,
           read the 16 actions; the predicted trace of a step is its history token afterwards
The reply adds "visual_trace" (5 points, image units, OPTIC pixel convention) for diagnostics.
--test-support-intervention empty leaves the support out entirely: the context holds only the target rollout
(length 0, start_pos 0, no support token).
Usage: python -m iclr_optic.policy_server (--run RUN | --config BINDING --checkpoint PT --checkpoint-sha256 HEX)
           --crossmae PTH --ready READY.json [--precision bf16] [--test-support-intervention {none,empty}]
--run RUN: a training run directory (binding.json, pass_20.pt and the sha256 in training_receipt.json).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import socket

import numpy as np

from icrt_optic._evaluation.common import POLICY_CAMERAS, read_expert
from icrt_optic._evaluation.icrt_policy_server import IcrtSession
from icrt_optic._evaluation.session import TEST_SUPPORT_INTERVENTIONS, OpticIcrtSession
from icrt_optic._training.action_codec import blank_support_coordinates, contract, encode
from iclr_optic.model import iclr_construction
from iclr_optic.visual_trace import episode_labels


class _TraceQuery(IcrtSession):
    """IcrtSession.predict with ICLR's trace token; OpticIcrtSession decodes and records around it."""

    def predict(self, observation: dict) -> dict:
        import base64
        from io import BytesIO
        from PIL import Image
        if self.mode_id is None:
            raise RuntimeError("Policy reset was not called")
        if self.last_observation is not None and self.last_action is None:
            raise RuntimeError("Executed action was not recorded after the previous query")
        if set(observation) != {"state", "images_png_base64"}:
            raise ValueError("Policy observation contains non-allowlisted fields")
        pixels = []
        for camera in POLICY_CAMERAS:
            with Image.open(BytesIO(base64.b64decode(observation["images_png_base64"][camera]))) as image:
                pixels.append(np.asarray(image.convert("RGB")).copy())
        rgb = np.stack(pixels)[None, None]
        state = np.asarray(observation["state"], dtype=np.float32)[None, None]
        if rgb.shape != (1, 1, 2, 256, 256, 3) or state.shape != (1, 1, 8):
            raise ValueError("Unexpected policy input shapes")
        current = {"observation": self.preprocessor(self.torch.from_numpy(rgb).to(self.device)),
                   "proprio": self.torch.from_numpy(state).to(self.device)}
        query = dict(current)
        if self.last_observation is not None:
            query = {key: self.torch.cat([self.last_observation[key], value], dim=1) for key, value in current.items()}
        query["action"] = self.last_action
        query["visual_trace"] = self.last_trace
        query["mode_id"] = self.torch.tensor([self.mode_id], dtype=self.torch.long, device=self.device)
        with self.torch.inference_mode(), self._autocast():
            actions, trace = self.model.forward_inference(query, self.start_pos)
        if not self.torch.isfinite(actions).all() or not self.torch.isfinite(trace).all():
            raise FloatingPointError("Nonfinite policy action or trace")
        if self.last_observation is not None:
            self.start_pos += 3
        self.last_observation = current
        self.last_action = None
        self.last_trace = trace[:, None].float()
        context_frames = self.start_pos // 3 + 1
        return {"actions": actions[0].float().cpu().tolist(), "visual_trace": trace[0].float().cpu().tolist(),
                "online_context_frames": context_frames,
                "beyond_trained_context": context_frames > self.trained_context_frames}


class IclrSession(OpticIcrtSession, _TraceQuery):
    def __init__(self, config, checkpoint, checkpoint_sha256, device, precision="bf16", *, crossmae,
                 test_support_intervention="none"):
        import torch
        if test_support_intervention not in TEST_SUPPORT_INTERVENTIONS:
            raise ValueError(f"Unknown test support intervention {test_support_intervention}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        trace = payload["binding"].get("visual_trace")
        del payload
        if trace is None:
            raise ValueError("Checkpoint was not trained with the ICLR visual trace")
        self.camera = trace["camera"]
        self.trace_points = int(trace["points"])
        with iclr_construction(num_visual_trace_points=self.trace_points,
                               loss_w_visual_trace=float(trace["loss_weight"]), random_mask_visual_trace=True):
            super().__init__(config, checkpoint, checkpoint_sha256, device, precision, crossmae=crossmae,
                             test_support_intervention=test_support_intervention)
        self.last_trace = None

    def reset(self, support_path: str, mode_id: int, seed: int, stride: int) -> dict:
        if mode_id not in (0, 1) or stride != 1:
            raise ValueError("Expected explicit mode_id 0/1 at the native rate")
        if stride != self.binding["stride"]:
            raise ValueError("Inference cadence differs from trained checkpoint")
        if self.binding["condition"] == "match" and mode_id != 0:
            raise ValueError("Match-only checkpoint requires frozen mode_id=0")
        if self.completed_passes != 20 or int(self.binding["passes"]) != 20:
            raise ValueError("The evaluation accepts only completed pass-20 checkpoints")
        self.mode_id = mode_id
        random.seed(seed); np.random.seed(seed % (2**32)); self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        self.model.reset(action_exec_horizon=1)
        with self.torch.inference_mode():
            for module in self.model.modules():
                for name in ("cache_k", "cache_v"):
                    cache = getattr(module, name, None)
                    if cache is not None:
                        cache.zero_()
        self.start_pos = 0
        self.last_observation = self.last_action = self.last_trace = None
        self._codec_pre_action_state = None
        receipt = {"stride": stride, "mode_id": mode_id,
                   "vision_only_support": bool(self.binding.get("vision_only_support", False)),
                   "trained_context_frames": self.trained_context_frames,
                   "training_condition": self.binding["condition"], "suite": self.binding["suite_id"],
                   "completed_passes": self.completed_passes, "inference_precision": self.precision, "batch_size": 1,
                   "checkpoint_sha256": self.checkpoint_sha256, "baseline": "iclr_visual_trace",
                   "visual_trace_points": self.trace_points, "action_representation": contract(),
                   "test_support_intervention": self.test_support_intervention}
        if self.test_support_intervention == "empty":  # true length 0: no support token at all, start_pos stays 0
            return {"support_native_frames": 0, "support_encoded_frames": 0, **receipt,
                    "context_start_pos": self.start_pos}
        episode = read_expert(support_path, POLICY_CAMERAS)
        rgb = np.stack([episode.images[camera] for camera in POLICY_CAMERAS], axis=1)
        proprio = episode.state
        traces = episode_labels(episode.state, self.camera, n=self.trace_points)
        controls = encode(proprio, episode.actions)
        eos = np.zeros((len(controls), 1), dtype=np.float32); eos[-1] = 1
        actions = np.concatenate([controls, eos], axis=-1)
        if self.binding.get("vision_only_support", False):
            proprio, actions = blank_support_coordinates(proprio, actions)
        with self.torch.inference_mode(), self._autocast():
            for first in range(0, len(controls), 16):
                last = min(first + 16, len(controls))
                data = {"observation": self.preprocessor(self.torch.from_numpy(rgb[None, first:last]).to(self.device)),
                        "proprio": self.torch.from_numpy(proprio[None, first:last]).to(self.device),
                        "action": self.torch.from_numpy(actions[None, first:last]).to(self.device),
                        "visual_trace": self.torch.from_numpy(traces[None, first:last]).to(self.device)}
                # No mode embedding on support, matching the target-only training contract.
                self.model.forward_inference(data, self.start_pos)
                self.start_pos += 3 * (last - first)
        return {"support_native_frames": len(episode.actions), "support_encoded_frames": len(controls), **receipt,
                "context_start_pos": self.start_pos}

def main() -> None:
    from icrt_optic._evaluation.policy_client import receive_json, send_json
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="training run directory: binding.json, pass_20.pt, training_receipt.json")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--crossmae", type=Path, required=True, help="pinned cross-mae-rtx-vitb.pth")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port and writes it to --ready")
    parser.add_argument("--test-support-intervention", choices=TEST_SUPPORT_INTERVENTIONS, default="none",
                        help="empty: the context holds no support at all (length 0), only the target rollout")
    args = parser.parse_args()
    if args.run is not None:
        receipt = json.loads((args.run / "training_receipt.json").read_text())
        args.config = args.config or args.run / "binding.json"
        args.checkpoint = args.checkpoint or args.run / "pass_20.pt"
        args.checkpoint_sha256 = args.checkpoint_sha256 or receipt["sha256"]
    if None in (args.config, args.checkpoint, args.checkpoint_sha256):
        parser.error("give --run, or --config, --checkpoint and --checkpoint-sha256")
    if args.ready.exists():
        raise FileExistsError("A new server needs a new readiness record")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    session = IclrSession(args.config, args.checkpoint, args.checkpoint_sha256, "cuda:0", args.precision,
                          crossmae=args.crossmae, test_support_intervention=args.test_support_intervention)
    # Same lifecycle as icrt_optic._evaluation.policy_server: one runner connection, then exit, so
    # optic.evaluate can wait for the server after each chunk.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", args.port))
        listener.listen(1)
        listener.settimeout(180)
        ready = {"pid": os.getpid(), "sid": os.getsid(0), "port": listener.getsockname()[1],
                 "checkpoint_sha256": args.checkpoint_sha256,
                 "test_support_intervention": args.test_support_intervention,
                 "start_ticks": int(Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19])}
        temporary = args.ready.with_suffix(".tmp")
        temporary.write_text(json.dumps(ready) + "\n")
        temporary.replace(args.ready)
        print(json.dumps({"status": "ready", **ready}), flush=True)
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(300)
            while True:
                try:
                    request = receive_json(connection)
                except ConnectionError:
                    break
                operation = request["operation"]
                try:
                    if operation == "reset":
                        response = session.reset(request["support_path"], int(request["mode_id"]),
                                                 int(request["seed"]), int(request["stride"]))
                    elif operation == "predict":
                        response = session.predict(request["observation"])
                    elif operation == "record":
                        response = session.record(request["action"])
                    else:
                        raise ValueError(f"Unsupported operation: {operation}")
                    send_json(connection, {"status": "ok", **response})
                except Exception as error:
                    send_json(connection, {"status": "error", "error": f"{type(error).__name__}: {error}"})
                    raise


if __name__ == "__main__":
    main()
