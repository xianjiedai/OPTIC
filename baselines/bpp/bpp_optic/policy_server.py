"""BPP policy server for OPTIC's evaluation (Suites 1, 2 and 3 at 10 Hz), framed JSON on 127.0.0.1.

Protocol (src/optic/policy.py), 4-byte big-endian length + UTF-8 JSON per message:
  {"operation": "reset", "support_path", "mode_id", "seed", "stride": 1} -> encodes the whole support as BPP's prompt
  {"operation": "predict", "observation": {"state": [8], "images_png_base64": {"image", "wrist_image"}}}
      -> {"actions": [[7], ...]}: the remaining actions of the current plan, first row = this step's action
  {"operation": "record", "action": [7]} -> the runner executed the first row; it leaves the plan
The server serves one runner connection and exits when the runner disconnects (optic.evaluate starts one server for
each chunk of cases).
BPP plans 16 actions from the last two observations and executes the first 12 (exec horizon) before planning
again, as BPP's LIBERO runner does. mode_id reaches the policy only for the unified model (bpp_optic.mode_encoder);
the single-rule and two-demonstration models and BPP's own checkpoints have no mode input and only record it.
The server seeds torch with the case's policy seed at every reset and samples with BPP's DDIM (eta 0), so a case's
rollout depends only on the checkpoint, the case and the GPU type.

A two-demonstration case sends support_path as a list; the supports are chunked one by one and their prompts are
concatenated in time, first support first, as bpp_optic.dataset builds the training prompts of the two_demo model.
The concatenation must fit BPP's prompt position table (max_sequence_length frames), as a single support must.

Input ablations: a checkpoint trained with task.dataset.zero_state=all (or zero_image=all) gets zeroed low-dimensional
inputs (black images) in the support prompt and in every observation, as in its training; the server reads both
settings from the checkpoint.

--empty-context evaluates the model with a context of length 0: the support is not read, and the encoded-prompt cache
that BPP's prompt encoder would build for a 0-step prompt, a (1, 0, D) token tensor with a (1, 0) mask, is set
directly (BPP's encoder cannot encode 0 frames: its low-dimensional tokenizer reshapes with an inferred size). The
prompt-with-obs decoder then attends only to the model's learned attention-sink tokens. Model code and weights are
unchanged; the unified model still gets the case's mode id.

--image-convention optic (default) feeds OPTIC's images unchanged, as in bpp_optic training. libero_bpp flips
them left-right first, which gives the vertically flipped renders BPP's LIBERO data uses; it is only for running
BPP's released LIBERO checkpoint zero-shot.

Usage: python -m bpp_optic.policy_server (--run RUN | --checkpoint CKPT) --ready READY.json [--port 0] [--device cuda:0]
           [--exec-horizon 12] [--image-convention {optic,libero_bpp}] [--empty-context]
--run RUN: a training run directory of scripts/train.sh (its checkpoints/latest.ckpt).
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time

import numpy as np

MAX_PACKET_BYTES = 32 * 1024 * 1024


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _receive_exact(connection, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        packet = connection.recv(length - len(chunks))
        if not packet:
            raise ConnectionError("Runner disconnected")
        chunks.extend(packet)
    return bytes(chunks)


def receive_json(connection) -> dict:
    length = struct.unpack("!I", _receive_exact(connection, 4))[0]
    if length > MAX_PACKET_BYTES:
        raise ValueError("Oversized packet")
    return json.loads(_receive_exact(connection, length))


def send_json(connection, payload: dict) -> None:
    encoded = json.dumps(payload, allow_nan=False).encode()
    connection.sendall(struct.pack("!I", len(encoded)) + encoded)


def policy_images(images: np.ndarray, convention: str = "optic") -> np.ndarray:
    """(T, 256, 256, 3) uint8 in the OPTIC convention -> (T, 3, 224, 224) float32 policy input."""
    from bpp_optic.common import images_to_float_chw, resize_uint8
    if convention == "libero_bpp":
        images = images[:, :, ::-1]
    return images_to_float_chw(resize_uint8(np.ascontiguousarray(images)))


def concat_prompts(prompts: list[dict]) -> dict:
    """Prompts (batch dimension 1) of several supports, in order, concatenated in time."""
    if len(prompts) == 1:
        return prompts[0]
    return {"obs": {k: np.concatenate([p["obs"][k] for p in prompts], axis=1) for k in prompts[0]["obs"]},
            "action": np.concatenate([p["action"] for p in prompts], axis=1)}


def used_keys(shape_meta) -> list[str]:
    return [key for key, attr in shape_meta["obs"].items() if not attr.get("ignore_by_policy", False)]


def local_mode_encoder(cfg) -> None:
    """A unified checkpoint names its mode encoder (cfg.model.obs_encoder) by the module path of the package that
    trained it; serve it with this package's encoder, the same class."""
    from omegaconf import open_dict
    encoder = cfg.model.obs_encoder
    if str(encoder.get("_target_", "")).endswith(".mode_encoder.ModePairPromptObsEncoder"):
        with open_dict(encoder):
            encoder._target_ = "bpp_optic.mode_encoder.ModePairPromptObsEncoder"


def prompt_from_parquet(path, shape_meta, chunker, convention: str = "optic", zero_state: str = "none",
                        zero_image: str = "none") -> tuple[dict, int]:
    """A whole support episode -> BPP's prompt with a batch dimension of 1 (numpy) and its native frame count.

    Same arrays BPP's pair sampler loads (observations every prompt_chunk_n_actions-th frame from frame 0, every
    action), then BPP's own PromptActionChunker; then the input ablations of the checkpoint."""
    import pyarrow.parquet as pq
    from behavior_prompting.common.np_util import add_batch_dim
    from bpp_optic.common import (CAMERAS, ablates, action_to_bpp, decode_image, lowdim_from_state, zero_lowdim,
                                 zero_rgb)
    chunk = int(shape_meta["prompt_chunk_n_actions"])
    keys = [key for key in used_keys(shape_meta)
            if shape_meta["obs"][key].get("prompt_type") in ("observation", "proprioception")]
    table = pq.read_table(path, columns=["image", "wrist_image", "state", "actions", "frame_index"])
    frames = len(table)
    if not np.array_equal(np.asarray(table.column("frame_index").to_pylist()), np.arange(frames)):
        raise ValueError(f"Noncontiguous support {path}")
    lowdim = lowdim_from_state(np.asarray(table.column("state").to_pylist(), dtype=np.float32)[::chunk])
    obs = {key: lowdim[key] for key in keys if key in lowdim}
    for bpp_key, optic_key in CAMERAS:
        if bpp_key in keys:
            cells = table.column(optic_key).to_pylist()[::chunk]
            obs[bpp_key] = policy_images(np.stack([decode_image(cell) for cell in cells]), convention)
    missing = set(keys) - set(obs)
    if missing:
        raise ValueError(f"The checkpoint's prompt needs inputs OPTIC does not provide: {sorted(missing)}")
    action = action_to_bpp(np.asarray(table.column("actions").to_pylist(), dtype=np.float32))
    prompt = chunker.chunk_prompt(add_batch_dim({"obs": obs, "action": action}), obs_predownsampled=True)
    prompt["obs"] = {k: np.ascontiguousarray(v) for k, v in prompt["obs"].items()}
    if ablates(zero_state):
        zero_lowdim(prompt["obs"])
    if ablates(zero_image):
        zero_rgb(prompt["obs"])
    return prompt, frames


class BppSession:
    def __init__(self, checkpoint: Path, device: str, exec_horizon: int, image_convention: str,
                 empty_context: bool = False):
        import dill
        import hydra
        import torch
        from behavior_prompting.train_network.utils.prompt_util import PromptActionChunker
        self.torch = torch
        payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu", weights_only=False)
        from omegaconf import OmegaConf, open_dict
        self.cfg = payload["cfg"]
        self.zero_state = str(OmegaConf.select(self.cfg, "task.dataset.zero_state", default="none"))
        self.zero_image = str(OmegaConf.select(self.cfg, "task.dataset.zero_image", default="none"))
        weights = payload["state_dicts"]["model"]
        # The config of BPP's released LIBERO checkpoint has no use_pool_modality_pos_embed entry (the flag defaults
        # to True) and its model has no such embedding; take the flag from the weights when the config lacks it.
        encoder = self.cfg.model.obs_encoder.obs_encoder
        if "use_pool_modality_pos_embed" not in encoder:
            with open_dict(encoder):
                encoder.use_pool_modality_pos_embed = any(k.endswith(".pool_modality_pos_embed") for k in weights)
        local_mode_encoder(self.cfg)
        self.policy = hydra.utils.instantiate(self.cfg.model)
        self.policy.load_state_dict(weights)
        self.policy.to(device).eval()
        self.uses_mode = hasattr(self.policy.obs_encoder, "mode_emb")
        self.device = device
        self.shape_meta = self.cfg.model.shape_meta
        self.chunker = PromptActionChunker(self.shape_meta)
        self.chunk = int(self.shape_meta["prompt_chunk_n_actions"])
        self.horizon = int(self.shape_meta["action"]["horizon"])
        if not 1 <= exec_horizon <= self.horizon:
            raise ValueError(f"exec horizon {exec_horizon} outside 1..{self.horizon}")
        self.exec_horizon = exec_horizon
        self.image_convention = image_convention
        obs = self.shape_meta["obs"]
        used = used_keys(self.shape_meta)
        self.rgb_keys = [key for key in used if obs[key]["type"] == "rgb"]
        self.lowdim_keys = [key for key in used if obs[key]["type"] == "low_dim"]
        self.obs_horizon = {key: int(obs[key]["horizon"]) for key in used}
        self.max_support_frames = int(self.shape_meta["max_sequence_length"])
        self.checkpoint_sha256 = sha256_file(checkpoint)
        self.empty_context = bool(empty_context)
        self.identity = {"policy": "bpp", "checkpoint": str(checkpoint), "checkpoint_sha256": self.checkpoint_sha256,
                         "task": str(self.cfg.task.name), "condition": str(self.cfg.task.get("condition", "")),
                         "prompt_chunk_n_actions": self.chunk, "action_horizon": self.horizon,
                         "exec_horizon": exec_horizon, "image_convention": image_convention,
                         "zero_state": self.zero_state, "zero_image": self.zero_image,
                         "empty_context": self.empty_context}
        self.ready = False

    def _set_empty_prompt(self, mode_id: int) -> None:
        """What PairPromptObsEncoder.prompt() caches for a 0-step prompt. After the per-step attention pool, the
        (1, 0, D) token view and the addition of prompt_pos_emb[:, :0] are shape-only, so the cache is an empty
        (1, 0, D) tensor with a (1, 0) mask; predict_action prepends the attention-sink tokens to it."""
        torch = self.torch
        encoder = self.policy.obs_encoder
        width = encoder.prompt_pos_emb.shape[-1]
        encoder.prompt_tokens_cache = torch.zeros((1, 0, width), dtype=encoder.prompt_pos_emb.dtype, device=self.device)
        encoder.prompt_mask_cache = torch.zeros((1, 0), dtype=torch.bool, device=self.device)
        encoder.is_prompted = True
        if self.uses_mode:
            encoder.mode_cache = torch.tensor([mode_id], device=self.device)

    def reset(self, support_path: str | list[str], mode_id: int, seed: int, stride: int = 1) -> dict:
        """support_path is one parquet, or a list prompted in order (two-demonstration cases)."""
        torch = self.torch
        if stride != 1:
            raise ValueError(f"BPP prompts with every support frame; stride {stride} is not supported")
        paths = [str(path) for path in support_path] if isinstance(support_path, list) else [support_path]
        if self.empty_context:
            prompts, frames, steps = [], 0, 0
        else:
            prompts = [prompt_from_parquet(path, self.shape_meta, self.chunker, self.image_convention,
                                           self.zero_state, self.zero_image) for path in paths]
            frames = sum(native for _, native in prompts)
            if frames > self.max_support_frames:
                raise ValueError(f"Support has {frames} frames, the prompt embedding holds {self.max_support_frames}")
            prompt = concat_prompts([p for p, _ in prompts])
            steps = prompt["action"].shape[1]
            prompt_dict = {"obs": {k: torch.from_numpy(v).to(self.device) for k, v in prompt["obs"].items()},
                           "action": torch.from_numpy(prompt["action"]).to(self.device),
                           "metadata": {"mask": torch.zeros((1, steps), dtype=torch.bool, device=self.device)}}
            if self.uses_mode:
                prompt_dict["metadata"]["mode_id"] = torch.tensor([mode_id], device=self.device)
        torch.manual_seed(seed)
        self.policy.reset(action_exec_horizon=self.exec_horizon)
        if self.empty_context:
            self._set_empty_prompt(mode_id)
        else:
            self.policy.prompt(prompt_dict)
        self.history = deque(maxlen=max(self.obs_horizon.values()))
        self.plan: list[list[float]] = []
        self.mode_id, self.ready, self.plans = mode_id, True, 0
        return {**self.identity, "support_native_frames": frames, "support_encoded_frames": int(steps),
                "support_count": len(prompts), "support_native_frames_each": [native for _, native in prompts],
                "mode_id": mode_id, "mode_used": self.uses_mode, "seed": seed}

    def _observation(self, observation: dict) -> dict:
        from PIL import Image
        from bpp_optic.common import CAMERAS, ablates, lowdim_from_state, zero_lowdim, zero_rgb
        state = np.asarray(observation["state"], dtype=np.float32)
        result = lowdim_from_state(state[None])
        result = {k: v[0] for k, v in result.items() if k in self.lowdim_keys}
        if ablates(self.zero_state):
            zero_lowdim(result)
        for bpp_key, optic_key in CAMERAS:
            if bpp_key in self.rgb_keys:
                raw = base64.b64decode(observation["images_png_base64"][optic_key])
                with Image.open(BytesIO(raw)) as image:
                    frame = np.array(image.convert("RGB"), dtype=np.uint8)
                if frame.shape != (256, 256, 3):
                    raise ValueError(f"{optic_key} is {frame.shape}, expected 256x256x3")
                result[bpp_key] = policy_images(frame[None], self.image_convention)[0]
        if ablates(self.zero_image):
            zero_rgb(result)
        return result

    def predict(self, observation: dict) -> dict:
        if not self.ready:
            raise RuntimeError("predict before reset")
        torch = self.torch
        self.history.append(self._observation(observation))
        replanned = False
        if not self.plan:
            from bpp_optic.common import action_from_bpp
            obs = {}
            for key, horizon in self.obs_horizon.items():
                frames = list(self.history)[-horizon:]
                frames = [frames[0]] * (horizon - len(frames)) + frames  # pad with the first observation
                obs[key] = torch.from_numpy(np.stack([f[key] for f in frames])[None]).to(self.device)
            with torch.inference_mode():
                action = self.policy.predict_action(obs)["action"].float().cpu().numpy()[0]
            self.plan = action_from_bpp(action)[:self.exec_horizon].tolist()
            self.plans += 1
            replanned = True
        return {"actions": self.plan, "replanned": replanned, "plans": self.plans}

    def record(self, action: list) -> dict:
        if not self.plan:
            raise RuntimeError("record without a planned action")
        self.plan.pop(0)
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="training run directory: checkpoints/latest.ckpt")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exec-horizon", type=int, default=12)
    parser.add_argument("--image-convention", choices=("optic", "libero_bpp"), default="optic")
    parser.add_argument("--empty-context", action="store_true", help="context of length 0: the support is not read")
    args = parser.parse_args()
    if (args.run is None) == (args.checkpoint is None):
        parser.error("give --run RUN or --checkpoint CKPT")
    checkpoint = args.checkpoint if args.checkpoint is not None else args.run / "checkpoints/latest.ckpt"
    if args.ready.exists():
        raise FileExistsError("A new server needs a new readiness record")
    os.environ.setdefault("WANDB_MODE", "disabled")
    import torch
    torch.set_num_threads(4)
    session = BppSession(checkpoint.resolve(), args.device, args.exec_horizon, args.image_convention,
                         args.empty_context)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
        listener.listen(1)
        ready = {"pid": os.getpid(), "port": listener.getsockname()[1], **session.identity}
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
                        response = session.reset(request["support_path"], int(request["mode_id"]),
                                                 int(request["seed"]), int(request.get("stride", 1)))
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
            print(json.dumps({"status": "disconnected", "seconds": round(time.time() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
