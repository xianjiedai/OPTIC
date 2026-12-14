#!/usr/bin/env bash
# Train ICRT models on one node, one model per GPU. ASSIGNMENTS lists "gpu:suite:model[:ablation[:cacheGiB]]" entries;
# the default runs the eight models of Suites 1 and 3:
#   GPU 0-3  Suite 1 match, object, location, unified
#   GPU 4-7  Suite 3 match, object, location, unified
# Suite 2 on a 4-GPU node: ASSIGNMENTS="0:2:match 1:2:object 2:2:location 3:2:unified".
# Input ablations add a fourth field, all_state or all_image (python -m icrt_optic.training --input-ablation), and
# write to OUTPUT_ROOT/suite_<suite>_<ablation>; an optional fifth field sets that model's vision cache in GiB, e.g.
# ASSIGNMENTS="0:2:location:all_state:400 1:2:location:all_image:4".
# The data folders of the assigned suites are copied to node-local LOCAL_DATA first (once per node, under a flock
# when several launchers share LOCAL_DATA), each training view (suite and ablation) is built and audited once, then
# the trainers run in parallel. Running the script again resumes every model from its latest.pt.
#
# Required environment: DATA_ROOT (the OPTIC data: suiteN/ for every assigned suite), MODELS_ROOT (contains
# initialization/crossmae_rtx/), OUTPUT_ROOT.
# Optional: OPTIC_ROOT (the OPTIC repository with the training pairs; default: the repository that holds this one)
# ASSIGNMENTS (see above), TRAINER (icrt_optic.training; baselines/iclr/iclr_optic/launch_iclr.sh sets iclr_optic.training), SEED (empty:
# the recipe seed 0, exactly the recipe's commands; N: every trainer gets --seed N).
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPTIC_ROOT="${OPTIC_ROOT:-$(cd "$CODE_ROOT/../.." && pwd)}"
: "${DATA_ROOT:?}" "${MODELS_ROOT:?}" "${OUTPUT_ROOT:?}"
PYTHON="${PYTHON:-python3}"
LOCAL_DATA="${LOCAL_DATA:-/dev/shm/optic_data}"
VISION_CACHE_GIB="${VISION_CACHE_GIB:-0}"
PHASE="${PHASE:-complete}"
TRAINER="${TRAINER:-icrt_optic.training}"
SEED="${SEED:-}"
seed_args=()
if [[ -n $SEED ]]; then
  [[ $SEED =~ ^[0-9]+$ ]] || { echo "SEED must be a non-negative integer, got '$SEED'" >&2; exit 2; }
  seed_args=(--seed "$SEED")
fi
ASSIGNMENTS=(${ASSIGNMENTS:-0:1:match 1:1:object 2:1:location 3:1:unified \
  4:3:match 5:3:object 6:3:location 7:3:unified})
SUITES=($(for assignment in "${ASSIGNMENTS[@]}"; do echo "${assignment#*:}" | cut -d: -f1; done | sort -u))
# One training view per suite and ablation: "suite" or "suite:ablation".
VIEWS=($(for assignment in "${ASSIGNMENTS[@]}"; do
  IFS=: read -r _ suite _ ablation _ <<< "$assignment"; echo "$suite${ablation:+:$ablation}"; done | sort -u))
# The trainers run from CODE_ROOT: make the roots absolute first, so paths relative to the caller work.
mkdir -p "$OUTPUT_ROOT" "$LOCAL_DATA"
DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"
MODELS_ROOT="$(cd "$MODELS_ROOT" && pwd)"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"
LOCAL_DATA="$(cd "$LOCAL_DATA" && pwd)"
OPTIC_ROOT="$(cd "$OPTIC_ROOT" && pwd)"
LOGS="$OUTPUT_ROOT/logs"
cd "$CODE_ROOT"
mkdir -p "$LOGS"

copy_once() {  # copy_once SOURCE TARGET: copy unless a finished copy exists (TARGET/.copied)
  if [[ ! -f "$2/.copied" ]]; then
    echo "copy $1 -> $2"
    cp -a "$1/." "$2/"
    touch "$2/.copied"
  fi
}

# Launchers on one node share LOCAL_DATA (for example two with different OUTPUT_ROOTs): an exclusive lock per
# collection part lets one copy while the others wait, then they see .copied and skip.
command -v flock > /dev/null || echo "warning: no flock; launchers sharing $LOCAL_DATA must not start together" >&2
for suite in "${SUITES[@]}"; do
  for part in data meta; do
    source="$DATA_ROOT/suite$suite/$part"
    target="$LOCAL_DATA/suite$suite/$part"
    mkdir -p "$target"
    if command -v flock > /dev/null; then
      { flock 9; copy_once "$source" "$target"; } 9> "$target.lock"
    else
      copy_once "$source" "$target"
    fi
  done
done

suite_output() {  # suite [ablation]
  echo "$OUTPUT_ROOT/suite_$1${2:+_$2}"
}

for view in "${VIEWS[@]}"; do
  IFS=: read -r suite ablation <<< "$view"
  ablation_args=()
  [[ -n $ablation ]] && ablation_args=(--input-ablation "$ablation")
  "$PYTHON" -m "$TRAINER" --suite "$suite" --phase audit --condition all --data "$LOCAL_DATA" \
    --optic "$OPTIC_ROOT" --models-root "$MODELS_ROOT" --output "$(suite_output "$suite" "$ablation")" \
    "${ablation_args[@]}" "${seed_args[@]}" > "$LOGS/suite${suite}${ablation:+_$ablation}_audit.log" 2>&1
done

pids=()
names=()
for assignment in "${ASSIGNMENTS[@]}"; do
    IFS=: read -r gpu suite condition ablation cache <<< "$assignment"
    root="$(suite_output "$suite" "$ablation")"
    name="suite${suite}${ablation:+_$ablation}_${condition}"
    output="$root/$condition"
    ablation_args=()
    [[ -n $ablation ]] && ablation_args=(--input-ablation "$ablation")
    extra=()
    if [[ $PHASE == complete && -f "$output/latest.pt" ]]; then
      extra=(--resume)
    elif [[ "$(ls -A "$output" 2> /dev/null)" == data_audit.json ]]; then
      # Only the audit above wrote here, and the trainer writes data_audit.json again: no run to keep.
      rm "$output/data_audit.json" && rmdir "$output"
    elif [[ -e "$output" ]]; then
      # A run that never saved latest.pt cannot resume; keep it for inspection and start that model again.
      mv "$output" "$output.incomplete-$(date +%Y%m%d-%H%M%S)"
    fi
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -m "$TRAINER" --suite "$suite" --phase "$PHASE" \
      --condition "$condition" --data "$LOCAL_DATA" --optic "$OPTIC_ROOT" --models-root "$MODELS_ROOT" \
      --output "$root" --vision-cache-gib "${cache:-$VISION_CACHE_GIB}" "${ablation_args[@]}" --view-ready \
      "${seed_args[@]}" "${extra[@]}" > "$LOGS/${name}_${PHASE}.log" 2>&1 &
    pids+=($!)
    names+=("$name")
    echo "started ${names[-1]} on GPU $gpu (pid ${pids[-1]})"
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "${names[$i]} finished"
  else
    echo "${names[$i]} FAILED (see $LOGS/${names[$i]}_${PHASE}.log)"
    status=1
  fi
done
exit $status
