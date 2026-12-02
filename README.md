# OPTIC: Object-or-Position Tests for In-Context imitation learning

[Project page](https://xianjiedai.github.io/what-to-follow-page/) · [Dataset](https://huggingface.co/datasets/daixianjie/OPTIC) · Paper (coming soon)

OPTIC tests what a robot policy takes from a demonstration. The policy sees one demonstration (the *support*) and
then acts in a new scene (the *target*). Each test changes what the support shares with the target:

| Test | The support shares with the target |
| --- | --- |
| Match | the object and its position |
| Object-follow | the object, at another position |
| Spatial-follow | the position, with another object |

| Suite | Task |
| --- | --- |
| 1 | A Panda picks one of four objects and places it in a basket |
| 2 | A Panda pours candy from one of three cups into one of three receivers |
| 3 | A Panda inserts a cable plug into one of three coloured sockets |

Every test has three levels (L1–L3, increasingly far from training) of 60 cases, so a suite has 540 cases. The
suites run in MuJoCo (LIBERO, robosuite) at 10 Hz. A policy receives two 256×256 RGB cameras and the 8-D robot state
and returns a 7-D `OSC_POSE` action. The full protocol is in [`docs/protocol.md`](docs/protocol.md).

## Installation

Linux and Python 3.11 (Ubuntu 22.04 ships 3.10; `uv python install 3.11` is one way to get it):

```bash
git clone --recurse-submodules https://github.com/xianjiedai/OPTIC.git && cd OPTIC   # LIBERO comes as third_party/LIBERO
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
PYTHONPATH=src $PHYSICS_PYTHON -m pytest -q tests
```

## Data

The demonstrations, scene files and start states are on Hugging Face ([`daixianjie/OPTIC`](https://huggingface.co/datasets/daixianjie/OPTIC), CC BY 4.0):

```bash
.venv/bin/pip install "huggingface_hub>=0.23"
.venv/bin/python tools/download_data.py --data DATA              # all suites: DATA/suite1, DATA/suite2, DATA/suite3
.venv/bin/python tools/download_data.py --data DATA --suites 3   # one suite
.venv/bin/python tools/download_data.py --data DATA --3d --imop  # also the raw 3D data and the IMOP point clouds
```

Suite 1 is 26.7 GB, Suite 2 8.0 GB and Suite 3 2.9 GB. Each suite folder is a LeRobot v2.1 dataset, so it also loads
with LeRobot (for example `LeRobotDataset("OPTIC-suite3", root="DATA/suite3")` with `lerobot==0.3.3`).

The demonstrations were recorded with RGB only. `--3d` adds per-frame depth, segmentation and camera parameters of
both cameras, rendered afterwards by replaying each episode (Suite 1 5.4 GB, Suite 2 14.4 GB, Suite 3 4.8 GB; format
in [`docs/raw_3d.md`](docs/raw_3d.md)). `--imop` adds the point clouds that the IMOP baseline was trained and tested
on in the paper (2.6 GB).

## Train a model

Train on the training episodes of a suite (`split` `train` in `meta/scenes.jsonl`, the first episodes of the
dataset). `benchmarks/suiteN/training_pairs.json` lists, for every training target and rule, the episodes that may
serve as its support, and [`docs/protocol.md`](docs/protocol.md#training-pairs) gives the pairing rule and the mode
token of each rule.

## Evaluate a policy

Run your policy as a small server that speaks the protocol in [`src/optic/policy.py`](src/optic/policy.py)
(reset with the support, predict an action, record the executed action). [`examples/replay_server.py`](examples/replay_server.py)
is a complete server that replays the support's actions.

```bash
PYTHONPATH=src python -m optic.evaluate run --suite 1 --data DATA --output OUT/replay --mode-id 0 \
  --server "$PHYSICS_PYTHON examples/replay_server.py --ready {ready}"
PYTHONPATH=src python -m optic.evaluate summarize --suite 1 --results OUT/replay
```

[`docs/evaluation.md`](docs/evaluation.md) describes the server, the options and the outputs.

## Baselines

Three baselines of the paper train on OPTIC's data with the paper's recipe and serve their policy to `optic.evaluate`.
Each README gives the setup, the training and evaluation commands and the compute.

| Baseline | Directory | Model code |
| --- | --- | --- |
| ICRT | [`baselines/icrt`](baselines/icrt) | [`third_party/icrt`](third_party/icrt) |
| ICLR | [`baselines/iclr`](baselines/iclr) | ICRT plus ICLR's visual trace |
| BPP | [`baselines/bpp`](baselines/bpp) | [`third_party/behavior_prompting`](third_party/behavior_prompting) |

The other baselines of the paper will be added here.

## Citation

```bibtex
@article{optic,
  title   = {What to Follow in In-Context Imitation Learning},
  author  = {Dai, Xianjie and Mi, Li and Mouri Zadeh Khaki, Ahmad and Choi, Kyunghwan and Elhoseiny, Mohamed and Huang, Heye and Ding, Jian},
  journal = {arXiv preprint},
  year    = {to be added}
}
```

## License

The code is released under the Apache License 2.0 and the data under CC BY 4.0. Third-party material keeps its own
license; see [`NOTICE`](NOTICE).
