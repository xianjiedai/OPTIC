#!/usr/bin/env bash
# Prepare BPP's training data from the OPTIC data: prepare.sh DATA OUT [convert] [check] [two_demo] (default: all)
#   convert   OUT/suite<N>_train: replay.zarr (the training episodes) and pairs.json (match, object, location pairs)
#   check     python -m bpp_optic.check of every rule on OUT/suite<N>_train (CPU)
#   two_demo  OUT/suite<N>_two_demo for N in 1 and 2: pairs.json of the two-demonstration model (replay.zarr linked to
#             OUT/suite<N>_train), then python -m bpp_optic.check with two supports per prompt
# Environment: SUITES (default "1 2 3"), WORKERS (image conversion processes, default 16), BPP_PY. Logs: OUT/logs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
(( $# >= 2 )) || { sed -n '2,8p' "$0"; exit 2; }
data=$(absolute "$1") out=$(absolute "$2"); shift 2
stages=("$@"); (( ${#stages[@]} )) || stages=(convert check two_demo)
mkdir -p "$out/logs"
for stage in "${stages[@]}"; do
  for suite in ${SUITES:-1 2 3}; do
    case $stage in
      convert)
        if [[ -f $out/suite${suite}_train/receipt.json ]]; then echo "suite $suite already converted"; continue; fi
        "$BPP_PY" -m bpp_optic.convert --suite "$suite" --data "$data" --output "$out/suite${suite}_train" \
          --workers "${WORKERS:-16}" 2>&1 | tee "$out/logs/convert_suite${suite}.log" ;;
      check)
        for model in match object location; do
          "$BPP_PY" -m bpp_optic.check --converted "$out/suite${suite}_train" --data "$data" --condition "$model" \
            2>&1 | tee "$out/logs/check_suite${suite}_${model}.log"
        done ;;
      two_demo)
        [[ $suite == 3 ]] && continue  # the two-demonstration model is trained for Suites 1 and 2
        if [[ -f $out/suite${suite}_two_demo/receipt.json ]]; then echo "suite $suite two-demonstration pairs exist"
        else
          "$BPP_PY" -m bpp_optic.build_two_demo_pairs --suite "$suite" --base "$out/suite${suite}_train" \
            --out "$out/suite${suite}_two_demo" 2>&1 | tee "$out/logs/two_demo_pairs_suite${suite}.log"
        fi
        "$BPP_PY" -m bpp_optic.check --converted "$out/suite${suite}_two_demo" --data "$data" --condition two_demo \
          --supports-per-prompt 2 2>&1 | tee "$out/logs/check_suite${suite}_two_demo.log" ;;
      *) echo "unknown stage $stage"; exit 2 ;;
    esac
  done
done
