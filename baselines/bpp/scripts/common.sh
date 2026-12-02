# Paths of the BPP baseline, sourced by the other scripts: BPP_ROOT (baselines/bpp), OPTIC_ROOT (the repository),
# BPP_PY (the model environment's Python, default baselines/bpp/envs/model/bin/python) and PYTHONPATH (bpp_optic and
# third_party/behavior_prompting). absolute PATH resolves a path given relative to the caller's directory.
BPP_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OPTIC_ROOT=$(cd "$BPP_ROOT/../.." && pwd)
BPP_PY=${BPP_PY:-$BPP_ROOT/envs/model/bin/python}
export PYTHONPATH=$BPP_ROOT:$OPTIC_ROOT/third_party/behavior_prompting${PYTHONPATH:+:$PYTHONPATH}
export WANDB_MODE=${WANDB_MODE:-offline}
absolute() { case $1 in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$PWD/$1" ;; esac; }
