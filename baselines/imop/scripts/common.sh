# Paths of the IMOP baseline, sourced by the other scripts: IMOP_ROOT (baselines/imop), OPTIC_ROOT (the repository),
# IMOP_PY (the model environment's Python, default baselines/imop/envs/model/bin/python), IMOP_CODE (IMOP itself,
# third_party/imop) and PYTHONPATH (imop_optic). absolute PATH resolves a path given relative to the caller's directory.
IMOP_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OPTIC_ROOT=$(cd "$IMOP_ROOT/../.." && pwd)
IMOP_PY=${IMOP_PY:-$IMOP_ROOT/envs/model/bin/python}
IMOP_CODE=${IMOP_CODE:-$OPTIC_ROOT/third_party/imop}
export PYTHONPATH=$IMOP_ROOT${PYTHONPATH:+:$PYTHONPATH}
absolute() { case $1 in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$PWD/$1" ;; esac; }
