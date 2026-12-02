#!/usr/bin/env python3
"""A minimal OPTIC policy server: it replays the support demonstration's actions open loop.

It shows the server side of the policy-server protocol (src/optic/policy.py) and gives a demonstration-copying
reference. After the demonstration's last action it keeps the arm still with the last gripper command.

  python -m optic.evaluate run --suite 1 --data DATA --output OUT/replay --mode-id 0 \
      --server "$PHYSICS_PYTHON examples/replay_server.py --ready {ready}"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from optic.policy import receive_json, send_json  # noqa: E402


def support_actions(support_path) -> np.ndarray:
    """The 7-D actions of the support; a two-demonstration case sends two paths, this server replays the first."""
    path = support_path[0] if isinstance(support_path, list) else support_path
    return np.asarray(pq.read_table(path, columns=["actions"]).column("actions").to_pylist(), dtype=np.float32)


def serve(connection: socket.socket) -> None:
    actions, step = np.zeros((1, 7), dtype=np.float32), 0
    while True:
        try:
            request = receive_json(connection)
        except ConnectionError:
            return  # the runner finished
        operation = request.get("operation")
        if operation == "reset":
            actions, step = support_actions(request["support_path"]), 0
            send_json(connection, {"status": "ok", "policy": "replay_support"})
        elif operation == "predict":
            if step < len(actions):
                action = actions[step]
            else:
                action = np.zeros(7, dtype=np.float32)
                action[6] = actions[-1, 6]
            send_json(connection, {"status": "ok", "actions": [action.tolist()]})
        elif operation == "record":
            step += 1
            send_json(connection, {"status": "ok"})
        else:
            send_json(connection, {"status": "error", "error": f"unknown operation {operation!r}"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ready", type=Path, required=True, help="JSON file to write {\"port\": N} to once listening")
    args = parser.parse_args()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        args.ready.write_text(json.dumps({"port": server.getsockname()[1]}))
        connection, _ = server.accept()
        with connection:
            serve(connection)


if __name__ == "__main__":
    main()
