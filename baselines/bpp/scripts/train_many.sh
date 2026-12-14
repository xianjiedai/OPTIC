#!/usr/bin/env bash
# Train several BPP models at once on one node, each with its own GPUs, exactly as train.sh trains each alone.
# Usage: MODELS="SUITE:MODEL ..." [GPUS_PER_MODEL=G] train_many.sh OUT_ROOT
#   model i gets GPUs i*G .. i*G+G-1 (default G = 1) and writes OUT_ROOT/suite_<SUITE>/<MODEL> (log next to it);
#   e.g. MODELS="1:match 1:object 1:location 3:match 3:object 3:location", or MODELS="2:object 2:location"
#   GPUS_PER_MODEL=4 on 8 GPUs. DATA_ROOT, SEED, ZERO_STATE and ZERO_IMAGE apply to every model (train.sh).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/common.sh"
(( $# == 1 )) && [[ -n ${MODELS:-} ]] || { sed -n '2,7p' "$0"; exit 2; }
root=$(absolute "$1")
read -r -a models <<< "$MODELS"
per=${GPUS_PER_MODEL:-1}
pids=()
for i in "${!models[@]}"; do
  suite=${models[$i]%%:*} model=${models[$i]#*:}
  out=$root/suite_$suite/$model
  gpus=$(seq -s, $((i * per)) $((i * per + per - 1)))
  mkdir -p "$(dirname "$out")"
  CUDA_VISIBLE_DEVICES=$gpus NPROC=$per MASTER_PORT=$((29500 + i)) "$here/train.sh" "$suite" "$model" "$out" \
    > "$out.log" 2>&1 &
  pids+=($!)
  echo "GPU $gpus: suite $suite $model -> $out (log $out.log)"
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${models[$i]} done"; else echo "${models[$i]} FAILED (see its log)"; status=1; fi
done
exit $status
