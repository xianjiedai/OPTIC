"""Single-client OPTIC ICRT policy server for Suites 1, 2 and 3 (framed JSON on 127.0.0.1).

Usage: python -m icrt_optic._evaluation.policy_server (--run RUN | --config BINDING --checkpoint PT --checkpoint-sha256 HEX)
           --crossmae PTH --ready READY.json [--precision bf16] [--test-support-intervention {none,empty}]
--run RUN: a training run directory (binding.json, pass_20.pt and the sha256 in training_receipt.json).
--test-support-intervention empty: the context holds no support at all (length 0), only the target rollout.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket


def main() -> None:
    from .session import OpticIcrtSession
    from .policy_client import receive_json, send_json
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="training run directory: binding.json, pass_20.pt, training_receipt.json")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--crossmae", type=Path, required=True, help="pinned cross-mae-rtx-vitb.pth")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--test-support-intervention", choices=("none", "empty"), default="none",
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
    session = OpticIcrtSession(args.config, args.checkpoint, args.checkpoint_sha256, "cuda:0", args.precision,
                               crossmae=args.crossmae, test_support_intervention=args.test_support_intervention)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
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
                        raise ValueError("Unknown policy operation")
                    send_json(connection, {"status": "ok", **response})
                except Exception as error:
                    send_json(connection, {"status": "error", "error": f"{type(error).__name__}: {error}"})
                    raise


if __name__ == "__main__":
    main()
