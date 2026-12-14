# Instant-Fold on OPTIC

The Instant-Fold baseline of OPTIC: a trainable in-context imitation policy that reads the demonstration's keyframes
as masked RGB-D images with gripper states and conditions a rectified-flow denoiser over DINOv3 features lifted to 3D.
It is trained on each suite and pairing rule with the settings of upstream's paper configuration
(`configs/paper/demo_dense4_stateevt.yaml`). The model code is [`third_party/instant_fold`](../../third_party/instant_fold)
(upstream Instant-Fold, unchanged); this directory renders its inputs from OPTIC's data, trains it and serves it to
OPTIC's evaluation.

```text
ifold_optic/render.py         Instant-Fold's inputs of OPTIC episodes, rendered by exact replay (physics environment)
ifold_optic/convert.py        rendered training episodes -> training store, training pairs, normalizers
ifold_optic/model.py          upstream DenoiseActor for one arm with a 6-D rotation (and a mode token for unified)
ifold_optic/dataset.py        training samples in upstream's batch layout with the training pairs
ifold_optic/train.py          the trainer (DDP)
ifold_optic/policy_server.py  the policy server for optic.evaluate (observation extras)
ifold_optic/encoder.py        downloads upstream's released image encoder
scripts/                      render.sh, train.sh
tests/                        CPU tests
```

## Recipe

| Setting | Value |
| --- | --- |
| Model | upstream `DenoiseActor`: DINOv3 ViT-S/16+ (upstream's released merged-LoRA encoder, projection frozen), 64 scene tokens, dense spatio-temporal demonstration encoder (4 layers), state event memory, rectified flow with 10 steps, keypose head (weight 0.5), relative positions |
| Arm | one hand (`nhand=1`); the pose is xyz + 6-D rotation + gripper (10-D state, 9-D flow): the state encoders, the noisy-pose encoder and the two pose heads are widened, the rest is upstream's |
| Inputs | the `agentview` camera at 256×256: RGB and depth with a mask of the task objects (robot, table, floor and walls excluded), rendered by MuJoCo with its default geom groups 0–2 (collision geoms drawn), in the camera's OpenCV frame; demonstration = the support's keyframes |
| Keyframes | gripper state changes and the last frame (upstream); a frame is kept once the gripper moved ≥ 1 cm (upstream) or turned ≥ 0.1 rad (added for rotations in place) |
| Pairs | epoch e pairs each training target with `supports[e % K]` of `benchmarks/suiteN/training_pairs.json` |
| Optimizer | AdamW lr 1e-4, weight decay 1e-4, gradient clip 1.0, 5% warmup then cosine (per epoch), EMA 0.999, bf16, batch 64 |
| Length | 667 epochs of one random frame per training episode; the evaluated checkpoint is `ema_epoch667.pt` (EMA weights) |
| Policy | plans 4 poses and executes the first 2, each tracked with bounded `OSC_POSE` steps (≤ 5 cm and 0.5 rad per step, at most 3 steps per pose); the arm holds while the gripper opens or closes (3–6 steps) |

| Model | Training pairs | Mode input |
| --- | --- | --- |
| `match` (Match model) | Match pairing | none |
| `object` (Object specialist) | Object pairing | none |
| `location` (Spatial specialist) | Spatial pairing | none |
| `unified` (unified model) | Object and Spatial pairs of every target (twice the updates) | learned mode embedding (`object` 0, `location` 1), added to the state token |

## Setup

From the OPTIC repository root, after OPTIC's own setup (README: the clone with its submodules, the physics
environment `.venv`, the data in `DATA`). Linux with NVIDIA GPUs and Mesa's EGL for rendering on the CPU (Ubuntu:
`apt install libegl1 libegl-mesa0 libgl1-mesa-dri`), Python 3.10 (`uv python install 3.10` is one way to get it):

```bash
python3.10 -m venv baselines/instant_fold/envs/model
baselines/instant_fold/envs/model/bin/pip install -r baselines/instant_fold/requirements.txt   # PyTorch 2.11.0, CUDA 12.8
export IF_PY=$PWD/baselines/instant_fold/envs/model/bin/python
PYTHONPATH=baselines/instant_fold $IF_PY -m ifold_optic.encoder --output baselines/instant_fold/assets
PYTHONPATH=baselines/instant_fold:third_party/instant_fold:src $IF_PY -m pytest -q baselines/instant_fold/tests
```

The encoder is `checkpoints/pretrained_lora.pth` of Instant-Fold's assets on Hugging Face (128 MB, revision and
sha256 checked).

## Prepare

The demonstrations were recorded with RGB only. `scripts/render.sh` restores each needed episode exactly, replays its
recorded actions in the physics environment and renders Instant-Fold's inputs at the frames it keeps (training
episodes and the demonstrations of the benchmark cases); `convert.py` builds the training store:

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python
WORKERS=16 bash baselines/instant_fold/scripts/render.sh 3 DATA runs/ifold/renders     # runs/ifold/renders/suite3
PYTHONPATH=baselines/instant_fold $IF_PY -m ifold_optic.convert --suite 3 --renders runs/ifold/renders/suite3 \
  --data DATA/suite3 --output runs/ifold/store/suite3 --workers 16
```

Rendering runs on the CPU with Mesa's software renderer (llvmpipe), as for the paper's models: another OpenGL
implementation draws slightly different edge pixels and depths. It takes about 8 (Suite 1), 100 (Suite 2) and 4
(Suite 3) CPU process-hours; Suite 2 is slow because its physics is. The renders take 14 GB (Suite 1), 19 GB
(Suite 2) and 5 GB (Suite 3), the training stores about as much. A rerun continues where it stopped.

## Train

One model on the 8 GPUs of a node (about 25 GB of GPU memory per GPU):

```bash
bash baselines/instant_fold/scripts/train.sh 3 match runs/ifold/store runs/ifold/suite_3/match
```

`train.sh SUITE MODEL STORE OUT` writes `OUT/ema_epoch667.pt` (and `ema_epoch250.pt`, `ema_epoch500.pt`),
`latest.pt` (to resume), `config.json`, `train_log.jsonl` and `train.log`; a rerun resumes. Extra options go to
`ifold_optic.train`, for example `--seed 1` (give each seed its own `OUT`). The recipe uses 8 GPUs with 8 samples
each; `NPROC=N` keeps the global batch of 64 on another number of GPUs but changes the random streams of the ranks.

## Evaluate

Serve a run to OPTIC's evaluator (`--mode-id`: 0 for match and object, 1 for location, `test` for unified). The
server reads the demonstrations' renders and declares observation extras ([`docs/evaluation.md`](../../docs/evaluation.md#observation-extras)):
the live `agentview` RGB, depth and segmentation with collision geoms drawn, the scene's geom table and the grip-site
pose. The runners render them with Mesa like the training data, so they need Mesa's EGL vendor file:

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json MUJOCO_EGL_DEVICE_ID=0
SERVER="PYTHONPATH=baselines/instant_fold:third_party/instant_fold:src $IF_PY -m ifold_optic.policy_server \
  --run runs/ifold/suite_3/match --renders runs/ifold/renders/suite3 --ready {ready}"
PYTHONPATH=src $PHYSICS_PYTHON -m optic.evaluate run --suite 3 --data DATA --output OUT/ifold_match_s3 \
  --server "$SERVER" --mode-id 0 --gpus 0 --workers 8 --chunk 15
PYTHONPATH=src $PHYSICS_PYTHON -m optic.evaluate summarize --suite 3 --results OUT/ifold_match_s3
```

A server takes about 3 GB of GPU memory and seeds numpy and torch with the case's policy seed at every reset. The
policy asks for the camera renders only on the steps where it plans (every few steps), so the extras add little to
the simulation time. Test rounds (`--round 1`, `--round 2`) go to their own `--output`.

Adding `--empty-context` to the server evaluates the model without a demonstration, for example the Match model with
`--tests match`. Instant-Fold cannot take a context of length 0 without changes to its code, so the server never reads
the demonstration and passes the current frame, masked like the current input, as a one-frame demonstration whose frame is
masked out: no demonstration token reaches the scene fusion or the state event memory, and only the model's 4
demonstration-summary tokens, computed from the current frame, remain. `--renders` is not needed then.

## Compute

Training time of the paper's models on 8 NVIDIA H20 (96 GB):

| Training | Hours per model |
| --- | --- |
| Suite 1 match, object, location / unified | 1.4–1.5 / 2.7 |
| Suite 2 match, object, location / unified | 1.8–2.6 / 3.8 |
| Suite 3 match, object, location / unified | 0.7–0.8 / 1.3 |

Evaluating one model on its 540 cases takes about 6 (Suite 1), 50 (Suite 2) and 5 (Suite 3) simulator-process hours;
run many workers.

## Reproducibility

The renders are exact replays: with Mesa's software renderer they are bit-identical to the inputs of the paper's
models, and the policy server's live inputs are bit-identical to the renderer's on the same simulator state. The
server seeds numpy and torch with the case's policy seed at every reset, so a case's rollout depends only on the
checkpoint, the case and the GPU type. Training seeds every random stream (`--seed`), and its GPU kernels turned out
to be deterministic: retrained from this directory on 8 NVIDIA H20, all 12 models of the paper came out with the
paper's weights bit for bit (every tensor of `ema_epoch667.pt` and every line of the training log). Another GPU
model or number of GPUs, or other CUDA or PyTorch versions, may change the last bits. Trained checkpoints are not
distributed.

## Upstream

Instant-Fold is *Instant-Fold: In-Context Imitation Learning for Deformable Object Manipulation* by Yilong Wang,
Cheng Qian and Edward Johns ([paper](https://arxiv.org/abs/2606.04269),
[code](https://github.com/kelthuzadyl/Instant-Fold)), released under the MIT license ([`LICENSE.txt`](LICENSE.txt)).
Please cite it if you use this baseline:

```bibtex
@article{wang2026instant,
  title   = {Instant-Fold: In-Context Imitation Learning for Deformable Object Manipulation},
  author  = {Wang, Yilong and Qian, Cheng and Johns, Edward},
  journal = {arXiv preprint arXiv:2606.04269},
  year    = {2026}
}
```
