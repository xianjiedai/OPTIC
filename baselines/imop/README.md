# IMOP on OPTIC

The IMOP baseline of OPTIC: Invariance Matching One-shot Policy learning, trained on OPTIC's point clouds and training
pairs and served to OPTIC's evaluation. For each keyframe of the demonstration, IMOP finds the region the next gripper
pose is fixed to (its *invariant region*), finds that region in the live scene, matches the two regions point by
point and moves the demonstration's next gripper pose into the live scene by the resulting rigid motion. IMOP itself
is [`third_party/imop`](../../third_party/imop), used unchanged; this directory trains it on OPTIC and serves it to
OPTIC's evaluation.

```text
imop_optic/compat.py          PyTorch 2 versions of the three PyTorch3D / Open3D-ML operators IMOP uses
imop_optic/common.py          cameras, instance labels, point clouds, invariant-region labels, IMOP's sample layout
imop_optic/prepare.py         invariant-region labels and training pairs of a suite
imop_optic/dataset.py         the clouds behind IMOP's own pair dataset and collator
imop_optic/train.py           IMOP's training loop for one network
imop_optic/policy.py          IMOP's test-time procedure and the executor of its keyposes
imop_optic/policy_server.py   the policy server for optic.evaluate
scripts/                      prepare.sh, train_suite.sh
tests/                        CPU tests
```

## Method

| Setting | Value |
| --- | --- |
| Point clouds | four fixed 256×256 RGB-D cameras fused in the world frame: `agentview`, `frontview` and two side cameras added to the scene (positions below); task objects only (robot, table and floor removed by MuJoCo segmentation); colours in [−1, 1], Open3D normals, 5 mm voxels, farthest-point sampling to at most 5,000 points |
| Keyframes | frame 0, every gripper change, the last frame and a fixed number of keyframes in between (where the arm pauses, or the highest point while an object is held), so that every episode of a suite has the same number: 5 (Suite 1), 6 (Suite 2), 7 (Suite 3) |
| Instances | one per top-level body of the scene; Suite 2 candies are one instance; each Suite 3 socket is its own instance |
| Invariant region (training label) | before the grasp, the grasped instance; from the grasp on, the instance nearest the held object at the release |
| Pairs | IMOP pairs the k-th keyframes of two episodes, a training target and each of its demonstrations in `benchmarks/suiteN/training_pairs.json` |
| Networks | `invariant_region` (one per suite; it sees one demonstration at a time, sampled from the object pairs), `region_match` and `region_match_fine` (one each per rule), each with IMOP's configuration (`third_party/imop/configs/train_*.yaml`): AdamW, lr 1e-3 × batch size with 2,000 warmup steps then cosine to 1/100, gradient clipping; batch 5 and 45,000 updates (`invariant_region`), batch 4 and 46,875 updates (the other two) |
| Policy | per keyframe of the demonstration, one query: the next gripper pose and gripper state; the arm goes there in a straight line (1.5 cm / 0.08 rad waypoints tracked with bounded `OSC_POSE` deltas) and holds while the gripper moves; after the last keyframe it holds its pose |
| Removed | IMOP's RLBench heuristics (clustering for four tasks, color-word masks, choosing the demonstration by language, per-task overrides, height folding) and its motion planner |

| Suite | Left side camera: position, looks at | Right side camera: position, looks at |
| --- | --- | --- |
| 1 | (0.35, 0.80, 0.70), (0.00, 0.05, 0.05) | (0.35, −0.80, 0.70), (0.00, 0.05, 0.05) |
| 2 | (0.45, 0.85, 1.65), (−0.12, −0.05, 0.95) | (0.45, −0.95, 1.65), (−0.12, −0.05, 0.95) |
| 3 | (0.35, 0.75, 1.55), (0.00, 0.00, 0.95) | (0.35, −0.75, 1.55), (0.00, 0.00, 0.95) |

Both side cameras have a 50° vertical field of view. A model of one rule is `invariant_region` plus that rule's
`region_match` and `region_match_fine`: `match`, `object` and `location` per suite (the paper's Match model, Object
specialist and Spatial specialist). IMOP has no mode input, no unified model and no dual-demonstration model.

The point clouds of the training episodes and of every test demonstration are in the dataset
(`tools/download_data.py --imop`, `DATA/baselines/imop/suiteN/episode_XXXXXX.npz`, described in
`DATA/baselines/imop/README.md`). They were rendered by replaying each episode; farthest-point sampling starts at a
random point, so a new rendering would sample differently. At test time the policy builds the live cloud from the same
cameras, which the OPTIC runner renders for it (observation extras, [`docs/evaluation.md`](../../docs/evaluation.md)).

## Setup

From the OPTIC repository root, after OPTIC's own setup (README: the clone with its submodules, the physics
environment `.venv`, the data in `DATA` with `--imop`). Linux with an NVIDIA GPU, Python 3.10 (`uv python install
3.10` is one way to get it):

```bash
python3.10 -m venv baselines/imop/envs/model
baselines/imop/envs/model/bin/pip install -r baselines/imop/requirements.txt    # PyTorch 2.7.1 for CUDA 12.8
baselines/imop/envs/model/bin/python -m pytest -q baselines/imop/tests
```

`fpsample` is built from source during the install (a C++ compiler is needed). With `uv pip install`, add
`--index-strategy unsafe-best-match`: the requirements take PyTorch from its own index and the rest from PyPI.

## Prepare

The invariant-region labels and the training pairs of each suite (CPU, under a minute per suite):

```bash
bash baselines/imop/scripts/prepare.sh DATA runs/imop/data       # SUITES="3" for one suite
```

This writes `runs/imop/data/suiteN` (`episodes.json`, `pairs.json`, `receipt.json`); the training reads the clouds
in place. `prepare.py` checks the pairs it reads from `benchmarks/` against the digests it pins.

## Train

The seven networks of a suite, at once on the visible GPUs (`PER_GPU` networks per GPU, default 3, about 15 GB of GPU
memory each):

```bash
bash baselines/imop/scripts/train_suite.sh 3 DATA runs/imop/data/suite3 runs/imop/suite_3
```

Each network trains into `runs/imop/suite_3/<network>` (`last.pth`, a checkpoint every 5,000 updates, `log.txt`,
`train.log`); finished networks are skipped. `NETWORKS="invariant_region region_match_match"` trains a subset and
`SEED=N` another seed. One network alone:

```bash
PYTHONPATH=baselines/imop baselines/imop/envs/model/bin/python -m imop_optic.train --clouds DATA/baselines/imop/suite3 \
  --prepared runs/imop/data/suite3 --network region_match --condition match --out runs/imop/suite_3/region_match_match
```

## Evaluate

Serve a model to OPTIC's evaluator (`--mode-id`: 0 for match and object, 1 for location; IMOP does not read it). The
server asks the runner for the renders of the four cameras; render them with Mesa's software renderer, as the
training clouds were (`docs/evaluation.md`, Rendering):

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json MUJOCO_EGL_DEVICE_ID=0
SERVER="PYTHONPATH=baselines/imop baselines/imop/envs/model/bin/python -m imop_optic.policy_server \
  --run runs/imop/suite_3 --model match --suite {suite} --data DATA --ready {ready}"
PYTHONPATH=src .venv/bin/python -m optic.evaluate run --suite 3 --data DATA --output OUT/imop_match_s3 \
  --server "$SERVER" --mode-id 0 --gpus 0 --workers 8 --chunk 15
PYTHONPATH=src .venv/bin/python -m optic.evaluate summarize --suite 3 --results OUT/imop_match_s3
```

A server takes about 1.5 GB of GPU memory and seeds numpy and torch with the case's policy seed at every reset. The
runner renders the four cameras only on the steps where IMOP queries its next keypose (a few per case); the policy
ignores the two policy images.

## Compute

Training of the paper's networks on NVIDIA H20 (96 GB), one to three networks per GPU:

| Training | Hours per network |
| --- | --- |
| Suite 1 | 12–17 |
| Suite 2 | 10–14 |
| Suite 3 | 8.5–11.5 |

Evaluating one model on its 540 cases takes about 7 (Suite 1), 51 (Suite 2) and 6 (Suite 3) simulator-process hours;
run many workers.

## Reproducibility

Training seeds Python, numpy and torch (`--seed`, default 0), and the data loader's workers draw the pairs and the
augmentation from seeded generators, so every run sees the same batches; `invariant_region` and `region_match` train
to the same weights bit for bit (checked on NVIDIA H20). The server seeds numpy (the farthest-point sampling of the
live cloud) and torch with the case's policy seed at every reset. Some of the GPU kernels that `region_match_fine`
uses are not bitwise deterministic, so two trainings of it end with slightly different weights, and two evaluations of
one model give slightly different keyposes and, in some cases, a different outcome: compare IMOP models per cell rather
than case by case. Trained checkpoints are not distributed.

## Upstream

IMOP is *One-Shot Imitation Learning with Invariance Matching for Robotic Manipulation* by Xinyu Zhang and Abdeslam
Boularias ([paper](https://arxiv.org/abs/2405.13178), [code](https://github.com/mlzxy/imop)). Its repository has no
license file; OPTIC therefore only refers to it (`third_party/imop`, a git submodule at commit `ca23524`) and includes
none of its code. The files of this directory are OPTIC's own. Please cite IMOP if you use this baseline:

```bibtex
@article{zhang2024imop,
  title   = {One-Shot Imitation Learning with Invariance Matching for Robotic Manipulation},
  author  = {Xinyu Zhang and Abdeslam Boularias},
  journal = {arXiv preprint arXiv:2405.13178},
  year    = {2024}
}
```
