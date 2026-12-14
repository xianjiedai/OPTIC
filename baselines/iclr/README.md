# ICLR on OPTIC

The ICLR baseline of OPTIC: the ICRT baseline ([`baselines/icrt`](../icrt)) plus ICLR's visual trace, one trace token
per step. The trace token is ported from the upstream ICLR code onto ICRT's model class
([`third_party/icrt`](../../third_party/icrt)) without changing it, and the model trains with exactly the ICRT recipe:
same data, training pairs, passes, optimizer, seed and frozen CrossMAE.

```text
iclr_optic/training.py        audit, preflight or train one suite's models (python -m iclr_optic.training)
iclr_optic/launch_iclr.sh     train several models, one per GPU (ICRT's launcher with the ICLR trainer)
iclr_optic/model.py           the trace token, its encoder and head, the two-pass inference
iclr_optic/visual_trace.py    the 5-point trace labels
iclr_optic/policy_server.py   the policy server for optic.evaluate
iclr_optic/config/            the policy camera of each suite
tests/                        CPU tests
```

## Method

What differs from ICRT; everything else is the ICRT recipe (`baselines/icrt/README.md`):

| | |
| --- | --- |
| Tokens per step | state, trace, action (ICRT: state, action) |
| Trace label | the end effector at 5 steps `linspace(t, T-1, 5)` of the episode, projected through the suite's fixed policy camera (`iclr_optic/config/camera_suiteN.json`), in units of the 256-pixel image |
| Outputs | the state token predicts the trace (L1 loss); the trace token predicts the 16 actions with ICRT's action head |
| Training input | demonstration trace tokens carry their labels; target trace tokens carry the label on a random fraction of the steps and zero elsewhere |
| Loss | (action loss + 0.3 × trace loss) / 1.3, on target steps |
| Inference | two passes per step: predict the trace with a zero trace token, then re-encode the step with it and read the actions |

The models of each suite are `match`, `object`, `location` and `unified` (the paper's Match model, Object specialist,
Spatial specialist and unified model), with ICRT's training pairs and mode tokens; ICLR has no dual-demonstration
model and no input ablations.

## Setup

ICLR uses the ICRT setup: the model environment `baselines/icrt/envs/model` and the CrossMAE weights in `MODELS`
(`baselines/icrt/README.md`, Setup). From the OPTIC repository root:

```bash
baselines/icrt/envs/model/bin/python -m pytest -q baselines/iclr/tests
```

## Train

One model, on one GPU:

```bash
PY=baselines/icrt/envs/model/bin/python
PYTHONPATH=baselines/iclr:baselines/icrt $PY -m iclr_optic.training --suite 3 --phase complete --condition match \
  --data DATA --models-root MODELS --output runs/iclr/suite_3
```

The run is `runs/iclr/suite_3/match`; the training view also holds the trace labels (`visual_trace_labels.npz`). The
other options are ICRT's (`--phase audit`, `--phase preflight`, `--resume`, `--seed N`). Several models at once, one
per GPU:

```bash
DATA_ROOT=DATA MODELS_ROOT=MODELS OUTPUT_ROOT=runs/iclr PYTHON=$PWD/$PY \
  ASSIGNMENTS="0:3:match 1:3:object 2:3:location 3:3:unified" bash baselines/iclr/iclr_optic/launch_iclr.sh
```

## Evaluate

Serve a run to OPTIC's evaluator (`--mode-id`: 0 for match and object, 1 for location, `test` for unified):

```bash
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
SERVER="PYTHONPATH=baselines/iclr:baselines/icrt:third_party/icrt $PY -m iclr_optic.policy_server \
  --run runs/iclr/suite_3/match --crossmae MODELS/initialization/crossmae_rtx/cross-mae-rtx-vitb.pth --ready {ready}"
PYTHONPATH=src .venv/bin/python -m optic.evaluate run --suite 3 --data DATA --output OUT/iclr_match_s3 \
  --server "$SERVER" --mode-id 0 --gpus 0 --workers 12 --chunk 15
PYTHONPATH=src .venv/bin/python -m optic.evaluate summarize --suite 3 --results OUT/iclr_match_s3
```

`--test-support-intervention empty` on the server evaluates the model with an empty context, as for ICRT.

## Compute

Training on NVIDIA H20 (96 GB), one GPU per model:

| Training | Hours per model |
| --- | --- |
| Suite 1 match, object, location (5,040 updates) | 6.4 |
| Suite 1 unified | 10.9 |
| Suite 2 match, object, location (4,800 updates) | 7.5–7.8 |
| Suite 2 unified | 14.4 |
| Suite 3 match, object, location (2,700 updates) | 2.7 |
| Suite 3 unified | 4.9 |

## Reproducibility

As for ICRT: training and evaluation repeat bitwise on the same GPU model; on another GPU model a run starts from other
weights, like another seed. Trained checkpoints are not distributed.

## Upstream

ICLR is *ICLR: In-Context Imitation Learning with Visual Reasoning* by Toan Nguyen, Weiduo Yuan, Songlin Wei, Hui Li,
Daniel Seita and Yue Wang ([paper](https://arxiv.org/abs/2603.07530), [code](https://github.com/toannguyen1904/ICLR)),
released under the Apache 2.0 license ([`LICENSE.txt`](LICENSE.txt)). `iclr_optic/model.py` and
`iclr_optic/visual_trace.py` port its trace token and labels (commit `1f0f7c7`, `iclr/models/policy_libero/iclr_libero.py`
and `iclr/data/visual_trace_process_libero.py`) to OPTIC; each file's docstring describes the changes. Please cite it,
and ICRT (`baselines/icrt/README.md`), if you use this baseline:

```bibtex
@inproceedings{nguyen2026iclr,
  title     = {ICLR: In-Context Imitation Learning with Visual Reasoning},
  author    = {Toan Nguyen and Weiduo Yuan and Songlin Wei and Hui Li and Daniel Seita and Yue Wang},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026}
}
```
