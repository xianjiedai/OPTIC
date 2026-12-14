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

`support_path` is the demonstration's LeRobot parquet (a list of two parquets for a dual-demonstration case). Other
fields of the reset reply are copied into every result row under `policy`. A reset reply may include
`trained_context_frames` and `support_encoded_frames`; the runner then checks that the context holds the demonstration and
the full budget. The server writes `{"port": N}` to the path given as `{ready}` once it accepts connections, and
exits when the runner disconnects. [`examples/replay_server.py`](../examples/replay_server.py) is a complete example.

### Observation extras

A policy that needs more than the two images and the state, such as the target's instruction or live 3D
observations, declares it in its ready file: `{"port": N, "extras": {...}}` (the server command's `{suite}` tells it
which suite it serves). A ready file without `extras` changes nothing. All keys are optional
([`src/optic/extras.py`](../src/optic/extras.py)):

| Key | Value | The runner then |
| --- | --- | --- |
| `instruction` | `true` | adds `"instruction"` to the reset request: the target scene's instruction in `meta/scenes.jsonl` |
| `cameras` | `{camera: ["rgb", "depth", "segmentation"]}` | adds renders of these MuJoCo cameras to every predict observation |
| `camera_size` | pixels, default 256 | renders square images of this size |
| `geom_groups` | six flags, default `[0, 1, 1, 0, 0, 0]` | draws these MuJoCo geom groups (the visual geoms; `[1, 1, 1, 0, 0, 0]` adds the collision geoms) |
| `add_cameras` | `{name: {"position": [x, y, z], "look_at": [x, y, z], "fovy": 50}}` | adds fixed cameras (world frame) to every target scene; `cameras` may name them |
| `geoms` | `true` | adds the scene's geom table to the first predict observation after each reset |
| `sites` | `[site]`, e.g. `["gripper0_grip_site"]` | adds the world pose of these MuJoCo sites to every predict observation |

The predict observation then holds `"extras"`:

| Key | Content |
| --- | --- |
| `cameras` | `{camera: {"rgb", "depth", "segmentation", "fovy", "intrinsics", "extrinsics"}}`: `rgb` (H, W, 3) uint8, `depth` (H, W) float32 in metres along the optical axis, `segmentation` (H, W) int16, the geom id seen at each pixel (−1: none), each sent as the base64 text of its `.npy` file (`optic.extras.decode_array`); `intrinsics` `K` and `extrinsics` (camera to world, OpenCV axes) |
| `sites` | `{site: {"position": [3], "rotation": [3 × 3]}}`: MuJoCo's `site_xpos` and `site_xmat` (float64; JSON numbers round-trip exactly) |
| `geoms` | `geom_name`, `geom_body`, `geom_root_body`, `geom_role`, `geom_group`: one entry per geom id |

The renders follow the conventions of the raw 3D data ([`raw_3d.md`](raw_3d.md)): they are stored like the policy
images, mirrored left-right from the camera's own view (`optic.render3d.camera_view` undoes it), so `K[0, 0] < 0`;
the rotation of `extrinsics` is MuJoCo's `cam_xmat` with its y and z columns negated.

- **Fewer renders.** A predict reply may hold `"render_next": false`: the next predict observation then has no camera
  renders (sites and the geom table are unaffected). The first predict after each reset always has them. Renders are
  slow: with Mesa's software renderer, one 256 × 256 camera with all three images takes about 0.12 s, as long as a
  physics step of Suites 1 and 3. A policy that re-plans every few steps can skip the others.
- **Same rollout.** Extras are read from the live simulator between steps and never change it; added cameras have no
  mass or joints. A deterministic policy that ignores its extras repeats, step for step, its rollout without them.
- **OpenGL.** Renders depend slightly on the OpenGL implementation of the runner process (`raw_3d.md`): render with
  the one the policy was trained with, for example Mesa's software renderer (see Rendering below).
- **Size.** A message may hold up to 32 MB: about 40 cameras at 256 × 256 with all three images.
- `optic.evaluate` passes the ready file to the runner (`--extras READY`); pass it yourself when you start a runner
  directly.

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
Mesa (CPU) also works: `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`. The runner
renders on EGL device `MUJOCO_EGL_DEVICE_ID`, which `run` sets to the chunk's GPU unless the environment already sets
it; Mesa has a single device, so add `MUJOCO_EGL_DEVICE_ID=0` when you use it with `--gpus` other than 0.

**Test rounds.** `--round 1` or `--round 2` runs the cells with other case seeds; give each round its own `--output`.
Suite 3 rounds need their data directories once:

```bash
$PHYSICS_PYTHON tools/make_suite3_rounds.py --data DATA --round 1       # DATA/suite3_round1
```

## Dual demonstrations

Start your server, read its port from the ready file, and run the suite's runner on the dual-demonstration cases
(add `--extras READY` if the server declares observation extras):

```bash
PYTHONPATH=src $PHYSICS_PYTHON -m optic.suite1.runner --data DATA/suite1 --cases benchmarks/suite1/cases_two_demo.jsonl \
  --port PORT --mode-id 0 --output OUT/two_demo_s1
PYTHONPATH=src $PHYSICS_PYTHON -m optic.suite2.runner --data DATA/suite2 --cases benchmarks/suite2/cases_two_demo.jsonl \
  --port PORT --mode-id 0 --output OUT/two_demo_s2
```

## Reproducibility

Every case fixes its start, demonstration and seeds, and the runners are deterministic: a deterministic policy repeats its
results case by case on the same GPU type.
