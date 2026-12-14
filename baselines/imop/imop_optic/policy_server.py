"""IMOP policy server for OPTIC's evaluation (Suites 1, 2 and 3), framed JSON on 127.0.0.1.

Protocol (src/optic/policy.py), 4-byte big-endian length + UTF-8 JSON per message:
  {"operation": "reset", "support_path", "mode_id", "seed", "stride": 1} -> reads the support's IMOP clouds
      (DATA/baselines/imop/suiteN/<support parquet name>.npz) and finds its key regions
  {"operation": "predict", "observation": {"state": [8], "images_png_base64": {...}, "extras": {...}}}
      -> {"actions": [[7]], "render_next": bool}
  {"operation": "record", "action": [7]} -> nothing to do (the executor reads the arm's pose every step)
The server serves one runner connection and exits when the runner disconnects.

Observation extras (the ready file's "extras", optic.extras): the four cameras of the training clouds (agentview,
frontview and the suite's two added side cameras) as RGB, depth and segmentation at 256 x 256 with geom groups 0-2, the
scene's geom table and the grip-site pose. IMOP does not use the policy images. The live cloud is the fused
foreground of the four cameras, processed as the training clouds (common.process_cloud); it is needed only when IMOP
queries its next keypose, so every reply says whether the next request needs the renders (render_next).

The server seeds numpy and torch with the case's policy seed at every reset (the farthest-point sampling of a live
cloud starts at a random point drawn from numpy's global generator). IMOP takes no mode input; mode_id is recorded.

Usage: python -m imop_optic.policy_server --run RUN --model {match,object,location} --suite N --data DATA
           --ready READY.json [--imop third_party/imop] [--port 0] [--device cuda:0]
RUN holds invariant_region/last.pth, region_match_<model>/last.pth and region_match_fine_<model>/last.pth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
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


def support_clouds(clouds: Path, support_path) -> Path:
    """The IMOP clouds of a support episode: the file named like its parquet (episode_XXXXXX)."""
    if isinstance(support_path, list):
        raise ValueError("IMOP takes one demonstration; two-demonstration cases are not supported")
    path = Path(clouds) / (Path(support_path).stem + ".npz")
    if not path.is_file():
        raise FileNotFoundError(f"no IMOP clouds for the support {support_path} ({path})")
    return path


class ImopSession:
    def __init__(self, *, run: Path, model: str, suite: int, clouds: Path, imop: Path, device: str):
        from imop_optic.common import extras_declaration
        from imop_optic.policy import Imop, checkpoints
        paths = checkpoints(run, model)
        self.imop = Imop(imop=imop, checkpoints=paths, device=device)
        self.suite, self.clouds = suite, Path(clouds)
        self.extras = extras_declaration(suite)
        self.identity = {"policy": "imop", "model": model, "suite": suite,
                         "checkpoints": {k: str(v) for k, v in paths.items()},
                         "checkpoints_sha256": {k: sha256_file(v) for k, v in paths.items()}}
        self.executor = None

    def reset(self, support_path, mode_id: int, seed: int, stride: int = 1) -> dict:
        from imop_optic.policy import Executor
        if stride != 1:
            raise ValueError(f"IMOP reads the support's keyframes; stride {stride} is not supported")
        npz = support_clouds(self.clouds, support_path)
        np.random.seed(seed)
        keyframes = self.imop.load_support(npz)
        self.imop.torch.manual_seed(seed)
        self.executor = Executor(self.imop.query, lambda: self.imop.finished)
        self.foreground, self.not_found = None, 0
        return {**{k: v for k, v in self.identity.items() if k != "checkpoints"}, "support_clouds": npz.name,
                "support_keyframes": keyframes, "mode_id": mode_id, "seed": seed}

    def _cloud(self, cameras: dict) -> dict:
        from imop_optic.common import live_cloud, process_cloud
        xyz, rgb = live_cloud(cameras, self.foreground)
        p, c, n, _ = process_cloud(xyz, rgb, np.zeros(len(xyz), np.int64))
        return {"pcd": p, "rgb": c, "normal": n, "mask": np.zeros(len(p), np.int64)}

    def predict(self, observation: dict) -> dict:
        from imop_optic.common import GRIP_SITE, instance_labels, pose_matrix
        if self.executor is None:
            raise RuntimeError("predict before reset")
        extras = observation.get("extras") or {}
        if "geoms" in extras:
            labels, _ = instance_labels(extras["geoms"], self.suite)
            self.foreground = labels > 0
        if self.foreground is None:
            raise RuntimeError("the runner sent no geom table after the reset")
        site = extras["sites"][GRIP_SITE]
        T_now = pose_matrix(site["position"], site["rotation"])
        state = np.asarray(observation["state"], dtype=np.float32)
        queries = self.executor.queries

        def cloud():
            if "cameras" not in extras:
                raise RuntimeError("IMOP queries but the request has no camera renders")
            return self._cloud(extras["cameras"])
        action = self.executor.step(T_now, state, cloud)
        if self.executor.queries > queries:
            self.not_found += int(self.imop.last_info["not_found"])
        return {"actions": [action.tolist()], "render_next": self.executor.needs_cloud,
                "queries": self.executor.queries, "key_region_not_found": self.not_found}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", choices=("match", "object", "location"), required=True)
    parser.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--data", type=Path, help="the OPTIC data directory; the clouds are DATA/baselines/imop/suiteN")
    parser.add_argument("--clouds", type=Path, help="instead of --data: the suite's IMOP clouds directory")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--imop", type=Path, default=ROOT / "third_party/imop")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (args.data is None) == (args.clouds is None):
        parser.error("give --data DATA or --clouds DIR")
    if args.ready.exists():
        raise FileExistsError("A new server needs a new readiness record")
    clouds = args.clouds or args.data / f"baselines/imop/suite{args.suite}"
    import torch
    torch.set_num_threads(4)
    session = ImopSession(run=args.run.resolve(), model=args.model, suite=args.suite, clouds=clouds,
                          imop=args.imop, device=args.device)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
        listener.listen(1)
        ready = {"pid": os.getpid(), "port": listener.getsockname()[1], "extras": session.extras}
        temporary = args.ready.with_suffix(".tmp")
        temporary.write_text(json.dumps(ready) + "\n")
        temporary.replace(args.ready)
        print(json.dumps({"status": "ready", **ready, **session.identity}), flush=True)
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
                        response = {}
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
