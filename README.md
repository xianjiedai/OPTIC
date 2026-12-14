<div align="center">

# What to Follow in In-Context Imitation Learning

**OPTIC**: **O**bject-or-**P**osition **T**ests for **I**n-**C**ontext imitation learning

Xianjie Dai<sup>1,\*</sup> · Li Mi<sup>2,\*</sup> · Ahmad Mouri Zadeh Khaki<sup>1</sup> · Kyunghwan Choi<sup>1</sup> ·
Mohamed Elhoseiny<sup>3</sup> · Heye Huang<sup>1,†</sup> · Jian Ding<sup>3,†</sup>

<sup>1</sup>KAIST · <sup>2</sup>ETH Zurich · <sup>3</sup>KAUST<br>
<sup>\*</sup>Equal contribution · <sup>†</sup>Corresponding authors

[![Project page](https://img.shields.io/badge/Project-page-6f2f9f)](https://xianjiedai.github.io/what-to-follow-page/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.16879-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.16879)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-ef7a3d?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/daixianjie/OPTIC)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%7C%20CC%20BY%204.0-186b23)](#license)

<img src="docs/assets/teaser.jpg" width="85%" alt="A demonstration picks the carrot from slot A; in the test scene the carrot is in slot B and another object is in slot A, so the policy must choose: follow the object or the position.">

<br>

</div>

OPTIC tests what a robot policy takes from a demonstration. The policy sees one demonstration and then acts in a new
scene, the *target scene*. Each test changes what the demonstration shares with the target scene (the code calls the
demonstration the *support*):

| Test | The demonstration shares with the target scene |
| --- | --- |
| Match | the object and its position |
| Object-follow | the object, at another position |
| Spatial-follow | the position, with another object |

## Task suites

<p align="center">
  <img src="docs/assets/suites.jpg" width="100%" alt="The three task suites (placement, pouring, insertion), what object and position mean in each, and examples of the three levels L1 to L3.">
</p>

A Panda arm places one of four objects in a basket (Suite 1), pours candy from one of three cups into one of three
receivers (Suite 2) or inserts a cable plug into one of three color-coded sockets (Suite 3). Every test has three levels
(L1–L3, increasingly far from training) of 60 cases, so a suite has 540 cases. The suites run in MuJoCo (LIBERO,
robosuite) at 10 Hz. A policy receives two 256×256 RGB cameras and the 8-D robot state and returns a 7-D `OSC_POSE`
action. The full protocol is in [`docs/protocol.md`](docs/protocol.md).

## Installation

Linux and Python 3.11 (Ubuntu 22.04 ships 3.10; `uv python install 3.11` is one way to get it):

```bash
git clone https://github.com/xianjiedai/OPTIC.git && cd OPTIC
git submodule update --init   # LIBERO and the baselines' model code, in third_party/
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PHYSICS_PYTHON=$PWD/.venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
PYTHONPATH=src $PHYSICS_PYTHON -m pytest -q tests
```

## Data

The demonstrations, scene files and start states are on Hugging Face ([`daixianjie/OPTIC`](https://huggingface.co/datasets/daixianjie/OPTIC), CC BY 4.0):

```bash
.venv/bin/pip install "huggingface_hub>=0.23"
.venv/bin/python tools/download_data.py --data DATA              # all suites, in DATA/suite1-3
.venv/bin/python tools/download_data.py --data DATA --suites 3   # one suite
.venv/bin/python tools/download_data.py --data DATA --3d --imop  # plus raw 3D data, IMOP clouds
```

<details>
<summary>Sizes, rate limits, LeRobot, 3D data</summary>

<br>

Suite 1 is 26.7 GB, Suite 2 8.0 GB and Suite 3 2.9 GB. If Hugging Face answers 429 (too many requests), run the same
command again with `HF_HUB_DISABLE_XET=1`; files already downloaded are kept.

Each suite folder is a LeRobot v2.1 dataset, so it also loads with LeRobot (for example
`LeRobotDataset("OPTIC-suite3", root="DATA/suite3")` with `lerobot==0.3.3`).

The demonstrations were recorded with RGB only. `--3d` adds per-frame depth, segmentation and camera parameters of
both cameras, rendered afterwards by replaying each episode (Suite 1 5.4 GB, Suite 2 14.4 GB, Suite 3 4.8 GB; format
in [`docs/raw_3d.md`](docs/raw_3d.md)). `--imop` adds the point clouds that the IMOP baseline was trained and tested
on in the paper (2.6 GB).

</details>

## Evaluate a policy

Run your policy as a small server that speaks the protocol in [`src/optic/policy.py`](src/optic/policy.py)
(reset with the demonstration, predict an action, record the executed action). [`examples/replay_server.py`](examples/replay_server.py)
is a complete server that replays the demonstration's actions.

```bash
PYTHONPATH=src python -m optic.evaluate run --suite 1 --data DATA --output OUT/replay --mode-id 0 \
  --server "$PHYSICS_PYTHON examples/replay_server.py --ready {ready}"
PYTHONPATH=src python -m optic.evaluate summarize --suite 1 --results OUT/replay
```

[`docs/evaluation.md`](docs/evaluation.md) describes the server, the options and the outputs.

## Train a model

Train on the training episodes of a suite (`split` `train` in `meta/scenes.jsonl`, the first episodes of the
dataset). `benchmarks/suiteN/training_pairs.json` lists, for every training target and pairing, the episodes that
may serve as its demonstration, and [`docs/protocol.md`](docs/protocol.md#training-pairs) gives each pairing, its mode
token and the paper name of the model it trains.

## Baselines

Six baselines of the paper train on OPTIC's data with the paper's recipe and serve their policy to `optic.evaluate`.
Each README gives the setup, the training and evaluation commands and the compute.

| Baseline | Paper | Training and evaluation on OPTIC | Model code |
| --- | --- | --- | --- |
| ICRT | [arXiv 2408.15980](https://arxiv.org/abs/2408.15980) | [`baselines/icrt`](baselines/icrt) | [`third_party/icrt`](third_party/icrt) |
| ICLR | [arXiv 2603.07530](https://arxiv.org/abs/2603.07530) | [`baselines/iclr`](baselines/iclr) | ICRT plus ICLR's visual trace |
| BPP | [arXiv 2606.30457](https://arxiv.org/abs/2606.30457) | [`baselines/bpp`](baselines/bpp) | [`third_party/behavior_prompting`](third_party/behavior_prompting) |
| ContextFlow | ECCV 2026 | [`baselines/contextflow`](baselines/contextflow) | [`third_party/contextflow`](third_party/contextflow) |
| IMOP | [arXiv 2405.13178](https://arxiv.org/abs/2405.13178) | [`baselines/imop`](baselines/imop) | [`third_party/imop`](third_party/imop) |
| Instant-Fold | [arXiv 2606.04269](https://arxiv.org/abs/2606.04269) | [`baselines/instant_fold`](baselines/instant_fold) | [`third_party/instant_fold`](third_party/instant_fold) |

The other baselines of the paper will be added here.

## Citation

```bibtex
@article{optic,
  title   = {What to Follow in In-Context Imitation Learning},
  author  = {Dai, Xianjie and Mi, Li and Mouri Zadeh Khaki, Ahmad and Choi, Kyunghwan and Elhoseiny, Mohamed and Huang, Heye and Ding, Jian},
  journal = {arXiv preprint arXiv:2612.16879},
  year    = {2026}
}
```

## License

The code is released under the Apache License 2.0 and the data under CC BY 4.0. Third-party material keeps its own
license; see [`NOTICE`](NOTICE).
