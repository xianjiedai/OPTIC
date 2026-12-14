# ICRT on OPTIC

The ICRT baseline of OPTIC: the In-Context Robot Transformer trained from a random initialization with the frozen
CrossMAE vision encoder of the upstream checkpoints, one recipe for all three suites at 10 Hz. The model code is
[`third_party/icrt`](../../third_party/icrt) (upstream ICRT plus one commit: a learned mode token, dimension
overrides, strict CrossMAE loading, GPU image preprocessing); this directory trains it on OPTIC's data and training
pairs and serves it to OPTIC's evaluation.

```text
icrt_optic/training.py        audit, preflight or train one suite's models (python -m icrt_optic.training)
icrt_optic/launch_recipe.sh   train several models, one per GPU
icrt_optic/_training/         the trainer (trainer.py) and its data, model and state modules
icrt_optic/_evaluation/       the policy server (policy_server.py) for optic.evaluate
icrt_optic/config/recipe.json the recipe: trainer arguments and each suite's data and training pairs
config/                       the model configuration
tests/                        CPU tests
```

## Recipe

| Setting | Value |
| --- | --- |
| Initialization | random transformer (seed 0); frozen CrossMAE ViT-B; no policy checkpoint |
| Actions | the 7-D OSC action plus EOS, unnormalized; state unchanged |
| Supervision | all 16 future actions of each target step; the policy executes the first |
| Length | 20 passes; pass p pairs each training target with `supports[p % K]` of `benchmarks/suiteN/training_pairs.json`; `pass_20.pt` is the evaluated checkpoint |
| Optimizer | batch 8, lr 5e-4 with 5% linear warmup then cosine decay to 5e-5, weight decay 0.01, gradient clip 1.0 |
| Sequence | context 512 frames, stride 1, 10 fps |

| Model | Training pairs | Mode token |
| --- | --- | --- |
| `match` (Match model) | Match pairing | 0 |
| `object` (Object specialist) | Object pairing | 0 |
| `location` (Spatial specialist) | Spatial pairing | 1 |
| `unified` (unified model) | Object and Spatial pairs of the same target | the rule of each pair |
| `two_demo` (dual demonstrations, Suites 1 and 2) | two demonstrations per target from `training_pairs_two_demo.json` | 0 |

## Setup

From the OPTIC repository root, after OPTIC's own setup (README: the clone with its submodules, the physics
environment `.venv`, the data in `DATA`). Linux with NVIDIA GPUs, Python 3.11:

```bash
python3.11 -m venv baselines/icrt/envs/model
baselines/icrt/envs/model/bin/pip install -r baselines/icrt/requirements.txt      # PyTorch 2.7.1 for CUDA 12.8
baselines/icrt/envs/model/bin/hf download mlfu7/ICRT crossmae_rtx/cross-mae-rtx-vitb.pth \
  --revision 7724ed38ebc066a1a1aa5de031f63e310587f58a --local-dir MODELS/initialization   # sha256 2743c5a1…
PYTHONPATH=baselines/icrt:third_party/icrt baselines/icrt/envs/model/bin/python -m pytest -q baselines/icrt/tests
```

## Train

One model, on one GPU:

```bash
PY=baselines/icrt/envs/model/bin/python
PYTHONPATH=baselines/icrt $PY -m icrt_optic.training --suite 3 --phase complete --condition match \
  --data DATA --models-root MODELS --output runs/icrt/suite_3
```

The run is `runs/icrt/suite_3/match` (`binding.json`, `pass_20.pt`, `training_receipt.json`). `--phase audit`
checks the pairs without a GPU, `--phase preflight` runs two updates, `--resume` continues an interrupted run and
`--seed N` trains seed N. `--input-ablation all_state` (or `all_image`) zeroes the state (or the images) of the
demonstration and the target; give it its own `--output`. `--two-demo` trains the dual-demonstration model `two_demo` of
Suites 1 and 2 (`--nproc 8` trains it data parallel with the same global batch); give it its own `--output` too, for
example `runs/icrt/suite_1_two_demo`.

`icrt_optic/launch_recipe.sh` trains several models at once, one per GPU, from a copy of the data in `LOCAL_DATA`
(default `/dev/shm/optic_data`):

```bash
DATA_ROOT=DATA MODELS_ROOT=MODELS OUTPUT_ROOT=runs/icrt PYTHON=$PWD/baselines/icrt/envs/model/bin/python \
  ASSIGNMENTS="0:3:match 1:3:object 2:3:location 3:3:unified" bash baselines/icrt/icrt_optic/launch_recipe.sh
```

An assignment is `GPU:SUITE:MODEL[:ABLATION[:CACHE_GIB]]`; `SEED=N` trains seed N.

## Evaluate

Serve a run to OPTIC's evaluator (`--mode-id`: 0 for match and object, 1 for location, `test` for unified):

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
PY=baselines/icrt/envs/model/bin/python
SERVER="PYTHONPATH=baselines/icrt:third_party/icrt $PY -m icrt_optic._evaluation.policy_server \
  --run runs/icrt/suite_3/match --crossmae MODELS/initialization/crossmae_rtx/cross-mae-rtx-vitb.pth --ready {ready}"
PYTHONPATH=src .venv/bin/python -m optic.evaluate run --suite 3 --data DATA --output OUT/icrt_match_s3 \
  --server "$SERVER" --mode-id 0 --gpus 0 --workers 12 --chunk 15
PYTHONPATH=src .venv/bin/python -m optic.evaluate summarize --suite 3 --results OUT/icrt_match_s3
```

The server hashes and loads the 1.4 GB checkpoint before it reports ready. Adding
`--test-support-intervention empty` to the server evaluates the model with an empty context (no demonstration). For the
dual-demonstration cases, start the server yourself and run the suite's runner on `cases_two_demo.jsonl`
(`docs/evaluation.md`).

## Compute

Measured on NVIDIA H20 (96 GB), one GPU per model:

| Training | Hours per model |
| --- | --- |
| Suite 1 match, object, location (5,040 updates) | 6.1–6.5 |
| Suite 1 unified | 10.9 |
| Suite 2 match, object, location (4,800 updates) | 7.2–7.9 |
| Suite 2 unified | 14.3 |
| Suite 3 match, object, location (2,700 updates) | 2.7 |
| Suite 3 unified | 4.9 |

Evaluating one model on its 540 cases takes about 13 (Suite 1), 48 (Suite 2) and 12 (Suite 3) simulator-process
hours; run many workers per GPU.

## Reproducibility

Training is deterministic on a given GPU model: every update's loss and gradient norm, the final weights and the
per-case evaluation results repeat bitwise on the same GPU model. The transformer is initialized on the GPU, and
CUDA's random numbers for a seed differ between GPU architectures, so on another GPU model a run starts from other
weights, like another seed. The paper's models were trained on NVIDIA H20, except the Suite 1 `two_demo` model,
which was trained on an NVIDIA RTX PRO 5000; retrained on an H20 it behaves like another seed. Trained checkpoints
are not distributed.

## Upstream

ICRT is *In-Context Imitation Learning via Next-Token Prediction* by Letian Fu, Huang Huang, Gaurav Datta, Lawrence
Yunliang Chen, William Chung-Ho Panitch, Fangchen Liu, Hui Li and Ken Goldberg
([paper](https://arxiv.org/abs/2408.15980), [code](https://github.com/Max-Fu/icrt),
[checkpoints](https://huggingface.co/mlfu7/ICRT)), released under the Apache 2.0 license
([`LICENSE.txt`](LICENSE.txt)). Please cite it if you use this baseline:

```bibtex
@article{fu2024icrt,
  title   = {In-Context Imitation Learning via Next-Token Prediction},
  author  = {Letian Fu and Huang Huang and Gaurav Datta and Lawrence Yunliang Chen and William Chung-Ho Panitch and Fangchen Liu and Hui Li and Ken Goldberg},
  journal = {arXiv preprint arXiv:2408.15980},
  year    = {2024}
}
```
