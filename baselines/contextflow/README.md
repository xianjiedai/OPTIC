# ContextFlow on OPTIC

The ContextFlow baseline of OPTIC: in-context flow matching on π₀, which conditions the policy on frames, states and
actions of a demonstration, trained from π₀'s base weights on OPTIC's data and training pairs at 10 Hz. The model
code is [`third_party/contextflow`](../../third_party/contextflow) (ContextFlow at commit c6dee891, unchanged); this
directory trains it on OPTIC and serves it to OPTIC's evaluation.

```text
contextflow_optic/train.py          train one model (python -m contextflow_optic.train)
contextflow_optic/dataset.py        ContextFlow's dataset with the demonstration taken from the training pairs
contextflow_optic/data_config.py    the data configuration (ContextFlow's LIBERO transforms) and the dataset hook
contextflow_optic/train_config.py   ContextFlow's released configuration with OPTIC's data
contextflow_optic/pairs.py          the training pairs and their check (python -m contextflow_optic.pairs)
contextflow_optic/norm_stats.py     normalization statistics of the training episodes
contextflow_optic/policy_server.py  the policy server for optic.evaluate
contextflow_optic/check.py          server inputs = training inputs, bit for bit (CPU)
tests/                              CPU tests
```

## Recipe

| Setting | Value |
| --- | --- |
| Model | ContextFlow's released `ContextFlow` configuration: π₀ (PaliGemma with SigLIP, action expert) with ContextFlow's demonstration encoder; 2.17B parameters, 1.86B trained (the action expert is frozen and adapted with LoRA of rank 32) |
| Initialization | π₀ base weights (`s3://openpi-assets/checkpoints/pi0_base/params`) |
| Inputs | `image`, `wrist_image` (256 → 224), the 8-D state; the demonstration as 8 frames of both cameras and 128 state/action steps, evenly spaced over the whole demonstration; a text |
| Output | a plan of 50 future actions (7-D), by flow matching |
| Pairs | each training target with every demonstration of its rule in `benchmarks/suiteN/training_pairs.json`, expanded over all frames of the target; frames are drawn uniformly |
| Optimizer | AdamW (β 0.9, 0.95), no weight decay, lr 2.5e-5 after 1,000 warm-up steps, cosine decay to 2.5e-6 over the run, gradient clip 1.0, bf16, no weight averaging, seed 42 |
| Length | 35,000 steps of batch 32; the evaluated checkpoint is the last one (step 34999) |
| Statistics | mean/std normalization of state and actions over the training episodes, each frame once |
| Policy | executes the plan row by row and plans again every 20 steps in Suite 1, every 10 steps in Suites 2 and 3 |

| Model | Training pairs | Text (`--text`) |
| --- | --- | --- |
| `match` (Match model) | Match pairing | `fixed`: "do the same as the demonstration" |
| `object` (Object specialist) | Object pairing | `fixed` |
| `location` (Spatial specialist) | Spatial pairing | `fixed` |
| `unified` (unified model) | the Object-pairing demonstrations, then the Spatial-pairing demonstrations, of every target | `description`: the target episode's instruction from `meta/scenes.jsonl` |

ContextFlow has no mode input. The fixed sentence (the LeRobot task of every OPTIC episode) tells the model nothing
about the target; the unified model reads the target scene's instruction instead, which names the target object and
its position, so its results are text-conditioned and read differently from those of the other models.

## Setup

From the OPTIC repository root, after OPTIC's own setup (README: the clone with its submodules, the physics
environment `.venv`, the data in `DATA`). Linux with NVIDIA GPUs and [uv](https://docs.astral.sh/uv/). The model
environment is ContextFlow's locked environment plus JAX 0.5.3 (JAX 0.5.0 of the lock fails on drivers older than
CUDA 12.3):

```bash
(cd third_party/contextflow && GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT=../../baselines/contextflow/envs/model \
  uv sync --frozen)
uv pip install --python baselines/contextflow/envs/model/bin/python "jax[cuda12]==0.5.3"
PYTHONPATH=baselines/contextflow:src baselines/contextflow/envs/model/bin/python -m pytest -q baselines/contextflow/tests
```

On Blackwell GPUs (RTX PRO 5000/6000, B200) JAX needs newer CUDA libraries; without them it returns wrong actions
without an error. Add them in an environment that only runs on Blackwell:

```bash
uv pip install --python baselines/contextflow/envs/model/bin/python --no-deps nvidia-cublas-cu12==12.8.4.1 \
  nvidia-cuda-cupti-cu12==12.8.90 nvidia-cuda-nvcc-cu12==12.8.93 nvidia-cuda-nvrtc-cu12==12.8.93 \
  nvidia-cuda-runtime-cu12==12.8.90 nvidia-cudnn-cu12==9.8.0.87 nvidia-cufft-cu12==11.3.3.83 \
  nvidia-curand-cu12==10.3.9.90 nvidia-cusolver-cu12==11.7.3.90 nvidia-cusparse-cu12==12.5.8.93 \
  nvidia-nccl-cu12==2.26.2 nvidia-nvjitlink-cu12==12.8.93 nvidia-nvtx-cu12==12.8.90
```

Training downloads the π₀ base weights (12 GB) on first use into `~/.cache/openpi` (`OPENPI_DATA_HOME` moves it).
If that download fails, fetch the same weights from Google Cloud Storage and pass the printed path as `--pi0-base`:

```bash
baselines/contextflow/envs/model/bin/python -c "from openpi.shared import download; \
  print(download.maybe_download('gs://openpi-assets/checkpoints/pi0_base/params', gs={'token': 'anon'}))"
```

## Train

```bash
PY=baselines/contextflow/envs/model/bin/python
export PYTHONPATH=baselines/contextflow:src
$PY -m contextflow_optic.pairs --suite 3 --model location --data DATA/suite3          # the pair check (training runs it too)
$PY -m contextflow_optic.train --suite 3 --model location --data DATA/suite3 --run-dir runs/contextflow/s3_location
$PY -m contextflow_optic.train --suite 2 --model unified --data DATA/suite2 --run-dir runs/contextflow/s2_unified
```

Training uses every visible GPU for the batch of 32 (data parallel); the paper trained each model on 8 GPUs. One
96 GB GPU also holds the batch; on smaller GPUs add `--fsdp-devices N` to shard the model. The run directory gets
`receipt.json` (commits, pair check, statistics hash, settings), `assets/` (the statistics) and
`checkpoints/optic_s<N>_<model>/<model>/<step>` every 5,000 steps (about 16 GB each with the optimizer state).
`--resume` continues an interrupted run. `--stats-only` writes the statistics and the receipt and stops. Before
training, check that the server will feed the model what training fed it (CPU, no checkpoint needed); the check
loads the training data, which builds the Hugging Face datasets cache (`HF_HOME`) that training then reuses, so a
run can be prepared on a machine without GPUs:

```bash
$PY -m contextflow_optic.train --suite 3 --model location --data DATA/suite3 --run-dir runs/contextflow/s3_location \
  --stats-only
$PY -m contextflow_optic.check --suite 3 --model location --data DATA/suite3 --run-dir runs/contextflow/s3_location
```

## Evaluate

Serve a run to OPTIC's evaluator. The server takes the text mode and the suite from the run; the plan interval
defaults to the paper's (20 steps in Suite 1, 10 in Suites 2 and 3). ContextFlow ignores the mode token, so
`--mode-id 0` serves every model:

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
SERVER="PYTHONPATH=baselines/contextflow:src baselines/contextflow/envs/model/bin/python \
  -m contextflow_optic.policy_server --run runs/contextflow/s3_location --ready {ready}"
PYTHONPATH=src .venv/bin/python -m optic.evaluate run --suite 3 --data DATA --output OUT/contextflow_location_s3 \
  --server "$SERVER" --mode-id 0 --gpus 0 --workers 5 --chunk 15
PYTHONPATH=src .venv/bin/python -m optic.evaluate summarize --suite 3 --results OUT/contextflow_location_s3
```

A server holds one model in float32 (about 17 GB of GPU memory, so five fit on a 96 GB GPU) and compiles it before it
writes the ready file. The unified model's server asks the evaluator for the target scene's instruction
(`"extras": {"instruction": true}` in its ready file) and refuses a reset without it. `--checkpoint CKPT --suite N
--text {fixed,description}` serves a checkpoint directory outside a run. ContextFlow takes one demonstration, so it does not
run the dual-demonstration cases.

Adding `--empty-context` to the server evaluates the model with an empty context, for example the Match model with
`--tests match`. The demonstration is not read: its slots hold zeros, and every demonstration mask is set to
False after the input transforms, so no demonstration token takes a position or an attention weight. ContextFlow cannot
take a demonstration of length 0 (its image resize and image encoder fail on 0 frames).

## Compute

The paper's models trained on 8 NVIDIA H20 (96 GB) in about 12 hours each (35,000 steps at about 1.2 s per step,
after about 30 minutes of loading), except the Suite 1 and Suite 3 unified models, which trained on 8 NVIDIA RTX PRO
5000 (72 GB). Evaluation is simulation-bound: a rollout takes about 25 s of wall time per server, Suite 2's longest.

## Reproducibility

The training data are a deterministic function of the run: the pairs, the statistics, the order of the samples
(seed 42) and every sample's inputs are fixed, and `contextflow_optic.check` shows that the server builds the inputs
of a training sample bit for bit.

JAX's GPU kernels are not bitwise deterministic by default: some operations add with atomics, and XLA chooses
matrix-multiplication algorithms by timing them when it compiles. Two training runs with the same seed and data
therefore drift apart; on one machine with 8 H20, two runs already differed at step 100. XLA's deterministic mode
removes this. Set it before Python starts (JAX reads it once, when it initializes the GPUs):

```bash
XLA_FLAGS=--xla_gpu_deterministic_ops=true $PY -m contextflow_optic.train --suite 2 --model unified \
  --data DATA/suite2 --run-dir runs/contextflow/s2_unified
```

With the flag, two runs on that machine gave the same weights bit for bit, and so did this directory and the paper's
training code, at the same speed (checked over 200 steps). Identical weights also need the same GPU model and count
and the same driver, CUDA and JAX versions. The paper's models were trained without the flag, so a retrained model
matches them only within run-to-run variation, as a model of another seed would.

Inference runs on the same kernels: the server seeds the flow-matching noise with the case's policy seed at every
reset, but a case run twice can end differently. Compare cells, not single cases, and use test rounds (`--round 1`,
`--round 2`) to see the spread. Trained checkpoints are not distributed.

## Upstream

ContextFlow is *ContextFlow: In-Context Flow Matching for Robot Manipulation* by Jian Ding, Xianjie Dai, Roei Herzig,
Nussair Hroub, Jinjie Mai, Dengxin Dai, Bernard Ghanem and Mohamed Elhoseiny
([code](https://github.com/dingjiansw101/ContextFlow)), a fork of [openpi](https://github.com/Physical-Intelligence/openpi),
released under the Apache License 2.0. Please cite it if you use this baseline:

```bibtex
@inproceedings{ding2026contextflow,
  title     = {{ContextFlow}: In-Context Flow Matching for Robot Manipulation},
  author    = {Ding, Jian and Dai, Xianjie and Herzig, Roei and Hroub, Nussair and Mai, Jinjie and Dai, Dengxin and Ghanem, Bernard and Elhoseiny, Mohamed},
  booktitle = {ECCV},
  pages     = {277--294},
  year      = {2026}
}
```
