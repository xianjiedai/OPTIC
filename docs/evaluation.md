# Evaluating a policy

`python -m optic.evaluate` runs the protocol of [`protocol.md`](protocol.md) for one policy: 3 tests × 3 levels × 60
cases of a suite. The simulation runs in the physics environment of the README; the policy runs in its own process
(any environment) as a server.

## The policy server

The runners talk to the policy over TCP on 127.0.0.1 with framed JSON (a 4-byte big-endian length, then UTF-8 JSON),
defined in [`src/optic/policy.py`](../src/optic/policy.py):

| Request | Reply |
| --- | --- |
| `{"operation": "reset", "support_path", "mode_id", "seed", "stride": 1}` | `{"status": "ok", ...}` |
| `{"operation": "predict", "observation": {"state": [8], "images_png_base64": {"image", "wrist_image"}}}` | `{"status": "ok", "actions": [[7], ...]}`; the first row is executed |
| `{"operation": "record", "action": [7]}` | `{"status": "ok"}`; the action actually executed |

`support_path` is the support episode's LeRobot parquet (a list of two parquets for a two-demonstration case). Other
fields of the reset reply are copied into every result row under `policy`. A reset reply may include
`trained_context_frames` and `support_encoded_frames`; the runner then checks that the context holds the support and
the full budget. The server writes `{"port": N}` to the path given as `{ready}` once it accepts connections, and
exits when the runner disconnects. [`examples/replay_server.py`](../examples/replay_server.py) is a complete example.

## Running

```bash
export PHYSICS_PYTHON=/path/to/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl   # LIBERO: third_party/LIBERO
PYTHONPATH=src python -m optic.evaluate plan --suite 3                       # the 9 cells, their cases and data
PYTHONPATH=src python -m optic.evaluate run --suite 3 --data DATA --output OUT/my_policy \
  --server "/path/to/python my_server.py --checkpoint CKPT --ready {ready}" --mode-id 0 --gpus 0 1 --workers 4
PYTHONPATH=src python -m optic.evaluate summarize --suite 3 --results OUT/my_policy --output OUT/my_policy.md
```

- `--server` runs with `bash -c`; `{ready}`, `{gpu}`, `{mode_id}`, `{suite}`, `{test}` and `{level}` are filled in,
  and the server gets `CUDA_VISIBLE_DEVICES={gpu}`.
- `--mode-id 0` or `1` gives every case the model's own token; `--mode-id test` gives the test's token
  (Spatial-follow 1, otherwise 0).
- `--chunk` (default 60) is the number of cases per server and runner process; `--workers` chunks run at once, on
  `--gpus` in turn. With few cases (one test is 180 cases, 3 chunks at the default) a smaller `--chunk` such as 6 or 15
  gives every GPU work. `--limit K` runs the first K cases of each cell (for checks only); `--dry-run` lists the chunks.
- `--ready-timeout` (default 3600 s) is how long a server may take to load its model and write `{ready}`; large
  checkpoints on network storage can need several minutes when many servers start at once.
- Results go to `OUT/<test>_<level>/chunk-<k>.a<attempt>/results.jsonl` (one row per case) with an `.npz` per case
  (states and executed actions). Rerunning the same command skips cases that have a result.
- `summarize` prints successes out of 60 per test and level; `--model NAME=DIR` (repeatable) compares several models.

**Rendering.** On an NVIDIA GPU, EGL needs a GLVND vendor file for `libEGL_nvidia.so.0`. If your system has none,
write `{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}` to a file and point
`__EGL_VENDOR_LIBRARY_FILENAMES` at it; containers also need `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`.
Mesa (CPU) also works: `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`.

**Test rounds.** `--round 1` or `--round 2` runs the cells with other case seeds; give each round its own `--output`.
Suite 3 rounds need their data directories once:

```bash
$PHYSICS_PYTHON tools/make_suite3_rounds.py --data DATA --round 1       # DATA/suite3_round1
```

## Two demonstrations

Start your server, read its port from the ready file, and run the suite's runner on the two-demonstration cases:

```bash
PYTHONPATH=src $PHYSICS_PYTHON -m optic.suite1.runner --data DATA/suite1 --cases benchmarks/suite1/cases_two_demo.jsonl \
  --port PORT --mode-id 0 --output OUT/two_demo_s1
PYTHONPATH=src $PHYSICS_PYTHON -m optic.suite2.runner --data DATA/suite2 --cases benchmarks/suite2/cases_two_demo.jsonl \
  --port PORT --mode-id 0 --output OUT/two_demo_s2
```

## Reproducibility

Every case fixes its start, support and seeds, and the runners are deterministic: a deterministic policy repeats its
results case by case on the same GPU type.
