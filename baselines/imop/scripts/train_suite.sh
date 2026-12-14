#!/usr/bin/env bash
# Train the seven IMOP networks of one suite: invariant_region and, for each rule (match, object, location),
# region_match_<rule> and region_match_fine_<rule>, each into RUN/<network> (log RUN/<network>/train.log). The networks
# do not depend on each other; they run at once, PER_GPU networks per visible GPU (default 3, about 15 GB each), and
# finished ones (done.json) are skipped. NETWORKS="..." trains a subset; SEED=N trains seed N (default 0).
# Usage: train_suite.sh SUITE DATA PREPARED RUN      PREPARED: the suite's prepare.sh output (OUT/suiteN)
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/common.sh"
(( $# == 4 )) || { sed -n '2,6p' "$0"; exit 2; }
suite=$1 data=$(absolute "$2") prepared=$(absolute "$3") run=$(absolute "$4")
[[ -f $prepared/receipt.json ]] || { echo "no prepared data in $prepared (prepare.sh)"; exit 1; }
networks=${NETWORKS:-invariant_region region_match_match region_match_fine_match region_match_object
  region_match_fine_object region_match_location region_match_fine_location}
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
slots=$(( ${#gpus[@]} * ${PER_GPU:-3} ))
one() {  # gpu network
  local gpu=$1 name=$2 net rule
  case $name in
    invariant_region) net=invariant_region rule=object ;;   # sees one demonstration at a time, sampled from the object pairs
    region_match_fine_*) net=region_match_fine rule=${name#region_match_fine_} ;;
    region_match_*) net=region_match rule=${name#region_match_} ;;
    *) echo "unknown network $name"; return 2 ;;
  esac
  [[ -f $run/$name/done.json ]] && { echo "$name done"; return 0; }
  mkdir -p "$run/$name"
  (cd "$OPTIC_ROOT" && CUDA_VISIBLE_DEVICES=$gpu "$IMOP_PY" -m imop_optic.train --clouds "$data/baselines/imop/suite$suite" \
    --prepared "$prepared" --network $net --condition $rule --out "$run/$name" --imop "$IMOP_CODE" --seed "${SEED:-0}") \
    >> "$run/$name/train.log" 2>&1 && echo "$name done" || { echo "$name FAILED (see $run/$name/train.log)"; return 1; }
}
status=0 running=0 i=0
for name in $networks; do
  one "${gpus[$(( i % ${#gpus[@]} ))]}" "$name" & i=$((i + 1))
  if (( ++running >= slots )); then wait -n || status=1; running=$((running - 1)); fi
done
while (( running > 0 )); do wait -n || status=1; running=$((running - 1)); done
exit $status
