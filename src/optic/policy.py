"""The policy-server protocol: framed JSON over TCP between a suite runner and the policy under evaluation.

Each message is a 4-byte big-endian length followed by UTF-8 JSON:
  {"operation": "reset", "support_path", "mode_id", "seed", "stride": 1} -> {"status": "ok", ...}
  {"operation": "predict", "observation": {"state": [8], "images_png_base64": {"image", "wrist_image"}}}
      -> {"status": "ok", "actions": [[7], ...]}   (the first row is executed)
  {"operation": "record", "action": [7]} -> {"status": "ok"}       (the action actually executed)
`support_path` is the support episode's LeRobot parquet (a list of two parquets for a two-demonstration case).
The policy receives only the two 256x256 RGB cameras and the 8-D robot state, unless its server declares observation
extras in its ready file (optic.extras): then the reset request may carry "instruction" and each predict observation
"extras".
"""
from __future__ import annotations

import base64
from io import BytesIO
import json
import socket
import struct

import numpy as np

POLICY_CAMERAS = ("image", "wrist_image")
STATE_DIM = 8
MAX_PACKET_BYTES = 32 * 1024 * 1024


def observation_state(obs: dict) -> np.ndarray:
    """The 8-D policy state of a robosuite observation: end-effector XYZ, axis-angle, the two gripper joints."""
    quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(max(0.0, 1.0 - quat[3] ** 2))
    axis_angle = np.zeros(3) if denominator < 1e-8 else quat[:3] * (2.0 * np.arccos(quat[3]) / denominator)
    state = np.concatenate(
        (
            np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
            axis_angle,
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
        )
    ).astype(np.float32)
    if state.shape != (STATE_DIM,):
        raise ValueError(f"Expected {STATE_DIM}D LIBERO state, got {state.shape}")
    return state


def send_json(connection: socket.socket, payload: dict) -> None:
    encoded = json.dumps(payload, allow_nan=False).encode()
    if len(encoded) > MAX_PACKET_BYTES:
        raise ValueError("Oversized policy packet")
    connection.sendall(struct.pack("!I", len(encoded)) + encoded)


def _receive_exact(connection: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        packet = connection.recv(length - len(chunks))
        if not packet:
            raise ConnectionError("Policy server disconnected")
        chunks.extend(packet)
    return bytes(chunks)


def receive_json(connection: socket.socket) -> dict:
    length = struct.unpack("!I", _receive_exact(connection, 4))[0]
    if length > MAX_PACKET_BYTES:
        raise ValueError("Oversized policy packet")
    return json.loads(_receive_exact(connection, length))


def encode_observation(observation: dict) -> dict:
    """Allowlist: the policy receives the two cameras and the 8-D state, nothing else."""
    from PIL import Image
    state = np.asarray(observation["state"], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Policy requires finite state[8]")
    images = {}
    for camera in POLICY_CAMERAS:
        frame = np.asarray(observation[camera])
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Invalid policy image {camera}:{frame.shape}/{frame.dtype}")
        stream = BytesIO()
        Image.fromarray(frame).save(stream, format="PNG")
        images[camera] = base64.b64encode(stream.getvalue()).decode("ascii")
    return {"state": state.tolist(), "images_png_base64": images}


class PolicyClient:
    def __init__(self, host: str, port: int, timeout_seconds: float = 300, extras=None) -> None:
        """extras: the optic.extras.ObservationExtras of the server's declaration, or None (the standard inputs)."""
        self.socket = socket.create_connection((host, port), timeout=timeout_seconds)
        self.socket.settimeout(timeout_seconds)
        self.extras = extras

    def request(self, payload: dict) -> dict:
        send_json(self.socket, payload)
        result = receive_json(self.socket)
        if result.get("status") != "ok":
            raise RuntimeError(result.get("error", "Unknown policy server failure"))
        return result

    def reset(self, support_path, mode_id: int, seed: int, instruction: str | None = None) -> dict:
        request = {"operation": "reset", "support_path": support_path, "mode_id": mode_id, "seed": seed, "stride": 1}
        if self.extras is not None and self.extras.instruction:
            if not isinstance(instruction, str):
                raise ValueError("The server asks for the instruction; the runner has none for this case")
            request["instruction"] = instruction
        return self.request(request)

    def predict(self, observation: dict) -> np.ndarray:
        payload = encode_observation(observation)
        if self.extras is not None and (extras := self.extras.collect()):
            payload["extras"] = extras
        reply = self.request({"operation": "predict", "observation": payload})
        if self.extras is not None:
            self.extras.update(reply)
        actions = np.asarray(reply["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError("Invalid server action chunk")
        return actions

    def record_executed_action(self, action: np.ndarray) -> None:
        self.request({"operation": "record", "action": np.asarray(action, dtype=np.float32).tolist()})

    def close(self) -> None:
        self.socket.close()
