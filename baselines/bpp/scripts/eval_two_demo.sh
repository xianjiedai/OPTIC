#!/usr/bin/env bash
# Evaluate a BPP two-demonstration model on its suite's two-demonstration cases (benchmarks/suiteN/cases_two_demo.jsonl,
# views share_object and share_location): one policy server and one runner per shard of cases.
#   Suite 1: view x tier A/B/C x repeat 0-11 (12 cases a shard, 432 cases a view)
#   Suite 2: view x group seen/unseen/reserved x repeat 0-9 (6 cases a shard, 180 cases a view)
# Usage: eval_two_demo.sh {1,2} RUN OUT [server args]     (RUN: the training run directory of train.sh)
# Environment: DATA (the OPTIC data root, required), PHYSICS_PYTHON (required), MUJOCO_GL=egl and PYOPENGL_PLATFORM=egl
#   (as for optic.evaluate), READY_TIMEOUT (seconds a server may take to start, default 3600),
#   GPUS (used in turn, default "0"), PARALLEL (shards at a time, default 8), STAGGER (seconds
#   between shard starts, default 3), BPP_PY, SHARDS (a subset of shard names, e.g. "share_object_A_0"), LIMIT (first K
#   cases of each shard, for checks only), DRY_RUN=1 (print the shards, start nothing).
# Results: OUT/<view>_<tier or group>_<repeat>/results.jsonl; shards with a summary.json are kept on a rerun.
# Table: python -m bpp_optic.summarize_two_demo --suite SUITE --results OUT
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/common.sh"
(( $# >= 3 )) || { sed -n '2,14p' "$0"; exit 2; }
suite=$1 run=$(absolute "$2") out=$(absolute "$3"); shift 3
server_args=("$@")
case $suite in
  1) shards=($(for t in A B C; do for r in $(seq 0 11); do echo "$t:$r"; done; done)) level=--tier ;;
  2) shards=($(for g in seen unseen reserved; do for r in $(seq 0 9); do echo "$g:$r"; done; done)) level=--group ;;
  *) echo "SUITE must be 1 or 2 (the two-demonstration model is trained for Suites 1 and 2)"; exit 2 ;;
esac
if [[ -z ${DRY_RUN:-} ]]; then
  [[ -n ${DATA:-} && -n ${PHYSICS_PYTHON:-} ]] || { echo "Set DATA and PHYSICS_PYTHON first"; exit 2; }
  [[ -f $run/checkpoints/latest.ckpt ]] || { echo "no $run/checkpoints/latest.ckpt"; exit 1; }
  data=$(absolute "$DATA")
fi
read -r -a gpus <<< "${GPUS:-0}"
[[ -n ${DRY_RUN:-} ]] || mkdir -p "$out"
run_shard() {  # VIEW LEVEL:REPEAT GPU
  local shard=$out/$1_${2/:/_}
  if [[ -n ${DRY_RUN:-} ]]; then echo "$shard: --view $1 $level ${2%%:*} --repeat ${2#*:} on GPU $3"; return 0; fi
  rm -rf "$shard" "$shard.ready.json"
  CUDA_VISIBLE_DEVICES=$3 "$BPP_PY" -m bpp_optic.policy_server --run "$run" --ready "$shard.ready.json" \
    "${server_args[@]}" > "$shard.server.log" 2>&1 &
  local server=$! port=
  for _ in $(seq ${READY_TIMEOUT:-3600}); do
    [[ -f $shard.ready.json ]] && break
    kill -0 $server 2>/dev/null || { echo "$1/$2: the server exited (see $shard.server.log)"; return 1; }
    sleep 1
  done
  port=$("$BPP_PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['port'])" "$shard.ready.json") || {
    kill $server 2>/dev/null; echo "$1/$2: the server is not ready (see $shard.server.log)"; return 1; }
  (cd "$OPTIC_ROOT" && PYTHONPATH=$OPTIC_ROOT/src CUDA_VISIBLE_DEVICES= MUJOCO_EGL_DEVICE_ID=$3 \
    "$PHYSICS_PYTHON" -m optic.suite$suite.runner --data "$data/suite$suite" \
    --cases "$OPTIC_ROOT/benchmarks/suite$suite/cases_two_demo.jsonl" --port "$port" --mode-id 0 --output "$shard" \
    --view "$1" $level "${2%%:*}" --repeat "${2#*:}" ${LIMIT:+--limit $LIMIT}) > "$shard.runner.log" 2>&1
  local status=$?
  kill $server 2>/dev/null; wait $server 2>/dev/null
  if (( status == 0 )); then echo "$1/$2 done"; else echo "$1/$2 FAILED (see $shard.runner.log)"; return 1; fi
}
status=0 running=0 n=0
for view in share_object share_location; do
  for shard in "${shards[@]}"; do
    name=${view}_${shard/:/_}
    [[ -n ${SHARDS:-} && " $SHARDS " != *" $name "* ]] && continue
    [[ -f $out/$name/summary.json ]] && continue
    gpu=${gpus[$(( n++ % ${#gpus[@]} ))]}
    if [[ -n ${DRY_RUN:-} ]]; then run_shard "$view" "$shard" "$gpu"; continue; fi
    run_shard "$view" "$shard" "$gpu" &
    sleep "${STAGGER:-3}"
    if (( ++running >= ${PARALLEL:-8} )); then wait -n || status=1; ((running--)); fi
  done
done
while (( running > 0 )); do wait -n || status=1; ((running--)); done
exit $status
