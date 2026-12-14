#!/usr/bin/env bash
# Train one Instant-Fold model on all GPUs of the node (DDP, global batch 64): STORE/suiteN -> OUT.
# A rerun resumes from OUT/latest.pt. The recipe uses 8 GPUs (8 samples per GPU); another GPU count keeps the global
# batch but changes the per-GPU random streams.
# Usage: train.sh SUITE MODEL STORE OUT [ifold_optic.train options, e.g. --seed 1]
#   MODEL match, object, location or unified   env: ENCODER (default baselines/instant_fold/assets/checkpoints/
#   pretrained_lora.pth), NPROC (default: every visible GPU), MASTER_PORT (default 29500), IF_PY (model environment)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
base=$(cd "$here/.." && pwd)
root=$(cd "$base/../.." && pwd)
[[ $# -ge 4 && $1 =~ ^[123]$ && $2 =~ ^(match|object|location|unified)$ ]] || {
  echo "usage: train.sh SUITE MODEL STORE OUT [options]   (MODEL: match, object, location, unified)"; exit 2; }
s=$1 model=$2 store=$3/suite$1 out=$4; shift 4
py=${IF_PY:-$base/envs/model/bin/python}
encoder=${ENCODER:-$base/assets/checkpoints/pretrained_lora.pth}
nproc=${NPROC:-$(nvidia-smi -L | wc -l)}
[[ -f $store/pairs.json ]] || { echo "no training store $store (python -m ifold_optic.convert)"; exit 1; }
[[ -f $encoder ]] || { echo "no encoder $encoder (python -m ifold_optic.encoder)"; exit 1; }
(( nproc == 8 )) || echo "note: $nproc GPUs; the recipe uses 8 (8 samples per GPU)" >&2
mkdir -p "$out"
env PYTHONPATH=$base:$root/third_party/instant_fold${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} \
  "$py" -m torch.distributed.run --nproc_per_node="$nproc" --master_port="${MASTER_PORT:-29500}" \
  -m ifold_optic.train --data "$store" --condition "$model" --out "$out" --code "$root/third_party/instant_fold" \
  --encoder "$encoder" "$@" 2>&1 | tee -a "$out/train.log"
