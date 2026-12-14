# BPP on OPTIC

The BPP baseline of OPTIC: the Behavior Prompting Policy, a diffusion policy prompted with a whole demonstration,
trained from BPP's LIBERO recipe on OPTIC's data and training pairs at 10 Hz. Its prompt encoder pools each prompt
step (two CLIP ViT-B/16 camera tokens, the proprioception and the action chunk) into one token; a transformer decoder
lets the current observation attend to these tokens and four learned attention-sink tokens, and conditions a diffusion
U-Net that predicts 16 actions. The model code is
[`third_party/behavior_prompting`](../../third_party/behavior_prompting) (upstream BPP plus one commit: one prompt per
block of a training batch); this directory trains it on OPTIC and serves it to OPTIC's evaluation.

```text
bpp_optic/convert.py              training episodes -> BPP's zarr replay buffer + pairs.json (the training pairs)
bpp_optic/build_two_demo_pairs.py pairs.json of the dual-demonstration model
bpp_optic/dataset.py, train.py    BPP's dataset and TrainPolicyWorkspace with explicit training pairs
bpp_optic/mode_encoder.py         BPP's prompt encoder plus a learned mode embedding (unified model)
bpp_optic/policy_server.py        the policy server for optic.evaluate
bpp_optic/check.py                converter / trainer / server consistency checks (CPU)
bpp_optic/config/                 the Hydra configuration
scripts/                          prepare.sh, train.sh, train_many.sh, eval_two_demo.sh
tests/                            CPU tests
```

## Recipe

| Setting | Value |
| --- | --- |
| Model | BPP's `libero_policy_dunetp`: CLIP ViT-B/16 cameras at 224×224, prompt encoder with attention sinks, diffusion U-Net |
| Inputs | `image`, `wrist_image` (256 → 224, bilinear), state → `ee_pos`, `ee_ori` (rotation 6D), `gripper_states`; the 7-D action ↔ BPP's 10-D `[xyz, rot6d, gripper]` |
| Prompt | the whole demonstration: one observation per 10 actions (1 Hz) and every action; at most 500 demonstration frames |
| Pairs | pass p prompts each training target with `supports[p % K]` of `benchmarks/suiteN/training_pairs.json` |
| Batch | 100 = 4 targets × 25 timesteps, each block prompted with its own demonstration |
| Optimizer | AdamW, lr 5e-5 with 5% warmup then cosine, weight decay 1e-6, betas (0.95, 0.999), gradient clip 0.3, EMA, bf16 |
| Length | 20 passes; the evaluated checkpoint is `checkpoints/latest.ckpt` (EMA weights after pass 20) |
| Policy | observation horizon 2; plans 16 actions (16 DDIM steps) and executes 12 before planning again |

| Model | Training pairs | Mode input | GPUs in the paper |
| --- | --- | --- | --- |
| `match` (Match model) | Match pairing | none | 1 (Suite 2: 4) |
| `object` (Object specialist) | Object pairing | none | 1 (Suite 2: 4) |
| `location` (Spatial specialist) | Spatial pairing | none | 1 (Suite 2: 4) |
| `unified` (unified model) | Object and Spatial pairs of every target (twice the updates) | learned mode embedding (`object` 0, `location` 1) | 1 (Suite 2: 4) |
| `two_demo` (dual demonstrations, Suites 1 and 2) | `training_pairs_two_demo.json`: two demonstrations per prompt, concatenated in time | none | 4 |

With N GPUs (`NPROC=N`) each GPU takes N-th of every batch and the learning rate is divided by N (BPP's workspace
multiplies it by N), so the global batch, the number of updates and the schedule are those of one GPU.

## Setup

From the OPTIC repository root, after OPTIC's own setup (README: the clone with its submodules, the physics
environment `.venv`, the data in `DATA`). Linux with an NVIDIA GPU up to Hopper (the pinned PyTorch has no Blackwell
kernels), Python 3.10 (`uv python install 3.10` is one way to get it):

```bash
python3.10 -m venv baselines/bpp/envs/model
baselines/bpp/envs/model/bin/pip install -r baselines/bpp/requirements.txt      # PyTorch 2.7.1 for CUDA 12.6
PYTHONPATH=baselines/bpp:third_party/behavior_prompting baselines/bpp/envs/model/bin/python -m pytest -q baselines/bpp/tests
```

Training and the server build timm's `vit_base_patch16_clip_224.openai` (about 570 MB, downloaded into the Hugging
Face cache on first use); on a machine without internet access fetch it once:

```bash
PYTHONPATH=baselines/bpp:third_party/behavior_prompting baselines/bpp/envs/model/bin/python -c \
  "import timm; timm.create_model('vit_base_patch16_clip_224.openai', pretrained=True)"
```

## Prepare

Convert the training episodes into BPP's replay buffer and the training pairs, and check them (CPU; Suite 2 takes
about 4 hours with 12 processes, Suites 1 and 3 less):

```bash
bash baselines/bpp/scripts/prepare.sh DATA runs/bpp/data       # SUITES="3" for one suite
```

This writes `runs/bpp/data/suiteN_train` (`replay.zarr`, `pairs.json`, `receipt.json`) and, for Suites 1 and 2,
`runs/bpp/data/suiteN_two_demo` (the dual-demonstration pairs, the replay buffer linked). `convert.py` and
`build_two_demo_pairs.py` check the pairs they read from `benchmarks/` against the digests they pin.

## Train

One model (about 46 GB of GPU memory per process):

```bash
bash baselines/bpp/scripts/train.sh 3 match runs/bpp/suite_3/match
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 bash baselines/bpp/scripts/train.sh 2 location runs/bpp/suite_2/location
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 bash baselines/bpp/scripts/train.sh 1 two_demo runs/bpp/suite_1/two_demo
```

`train.sh SUITE MODEL OUT [hydra overrides]` reads `runs/bpp/data` (`DATA_ROOT=...` for another) and refuses an `OUT`
that has checkpoints. `SEED=N` trains seed N (the paper trains the Object and Spatial specialists with seeds 0, 1 and 2,
every other model with seed 0). `ZERO_STATE=all` (or `ZERO_IMAGE=all`) zeroes the state (or blacks the images) of the
demonstration and of every observation, in training and, read from the checkpoint, in the server; give it its own `OUT`.
`MASTER_PORT` must differ between multi-GPU models started at once. Besides `latest.ckpt` the configuration keeps the
5 passes of lowest training loss and every 10th pass (6.9 GB each); `checkpoint.topk.k=1
checkpoint.save_train_loss_ckpt_every=100` keeps fewer and does not change training.

`scripts/train_many.sh` starts several models on one node:

```bash
MODELS="1:match 1:object 1:location 3:match 3:object 3:location" bash baselines/bpp/scripts/train_many.sh runs/bpp
MODELS="2:object 2:location" GPUS_PER_MODEL=4 bash baselines/bpp/scripts/train_many.sh runs/bpp
```

## Evaluate

Serve a run to OPTIC's evaluator (`--mode-id`: 0 for match and object, 1 for location, `test` for unified):

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
SERVER="PYTHONPATH=baselines/bpp:third_party/behavior_prompting baselines/bpp/envs/model/bin/python \
  -m bpp_optic.policy_server --run runs/bpp/suite_3/match --ready {ready}"
PYTHONPATH=src .venv/bin/python -m optic.evaluate run --suite 3 --data DATA --output OUT/bpp_match_s3 \
  --server "$SERVER" --mode-id 0 --gpus 0 1 --workers 12 --chunk 15
PYTHONPATH=src .venv/bin/python -m optic.evaluate summarize --suite 3 --results OUT/bpp_match_s3
```

A server takes about 2.7 GB of GPU memory and seeds torch with the case's policy seed at every reset. Adding
`--empty-context` to the server evaluates the model with an empty context (the demonstration is not read; the decoder
attends only to the attention-sink tokens), for example the Match model with `--tests match`. Test rounds
(`--round 1`, `--round 2`; [`docs/evaluation.md`](../../docs/evaluation.md)) go to their own `--output`.

The dual-demonstration model runs on the dual-demonstration cases with one server and one runner per shard of cases:

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl DATA=DATA
GPUS="0 1" PARALLEL=8 bash baselines/bpp/scripts/eval_two_demo.sh 1 runs/bpp/suite_1/two_demo OUT/bpp_two_demo_s1
PYTHONPATH=baselines/bpp baselines/bpp/envs/model/bin/python -m bpp_optic.summarize_two_demo --suite 1 \
  --results OUT/bpp_two_demo_s1
```

## Compute

Training time of the paper's models on NVIDIA H20 (96 GB):

| Training | GPUs | Hours per model |
| --- | ---: | --- |
| Suite 1 match, object, location (and their input ablations) | 1 | 8.3–9.7 |
| Suite 3 match, object, location (and their input ablations) | 1 | 5.4–6.1 |
| Suite 2 match, object, location (and their input ablations) | 4 | 5.9–6.3 |
| Suite 1 / Suite 3 unified | 1 | 16.5 / 10.8 |
| Suite 2 unified | 4 | 12.0 |
| Suite 1 / Suite 2 two_demo | 4 | 3.4 / 7.0 |

Evaluating one model on its 540 cases takes about 5 (Suite 1), 40 (Suite 2) and 3 (Suite 3) simulator-process hours;
run many workers per GPU.

## Reproducibility

Training is deterministic on a given GPU model: the seed (`SEED`, default 0) fixes the initialization, the
augmentation, the diffusion noise and the batch order, and every update's loss and gradient norm, the final weights
and the per-case evaluation results repeat bitwise on the same GPU model. The server seeds torch with the case's policy
seed at every reset and samples with DDIM (eta 0). CUDA's random numbers for a seed differ between GPU architectures,
so on another GPU model a run behaves like another seed. Trained checkpoints are not distributed.

## Upstream

BPP is *What Enables In-Context Behavior Prompting for Manipulation?* by Austin Patel, Ben Pekarek, Joel Enrique
Castro Hernandez and Shuran Song ([paper](https://arxiv.org/abs/2606.30457),
[code](https://github.com/real-stanford/behavior_prompting)), released under the MIT license
([`LICENSE.txt`](LICENSE.txt)). Please cite it if you use this baseline:

```bibtex
@article{patel2026behaviorprompting,
  title   = {What Enables In-Context Behavior Prompting for Manipulation?},
  author  = {Austin Patel and Ben Pekarek and Joel Enrique Castro Hernandez and Shuran Song},
  journal = {arXiv preprint arXiv:2606.30457},
  year    = {2026}
}
```
