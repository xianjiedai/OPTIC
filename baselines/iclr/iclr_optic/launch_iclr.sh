#!/usr/bin/env bash
# Train ICLR models with ICRT's launcher (baselines/icrt/icrt_optic/launch_recipe.sh), one model per GPU; only the
# trainer differs (ICRT plus the ICLR visual trace). Same environment as that launcher: DATA_ROOT, MODELS_ROOT,
# OUTPUT_ROOT, [OPTIC_ROOT, PYTHON, LOCAL_DATA, VISION_CACHE_GIB, PHASE, ASSIGNMENTS, SEED]; ICLR assignments are
# GPU:SUITE:MODEL with MODEL one of match, object, location, unified (no ablation field, no two_demo).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # baselines/iclr
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" TRAINER=iclr_optic.training \
  exec bash "$HERE/../icrt/icrt_optic/launch_recipe.sh" "$@"
