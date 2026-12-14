#!/usr/bin/env bash
# Invariant-region labels and training pairs of each suite (imop_optic.prepare; CPU, a few minutes per suite).
# Usage: [SUITES="1 2 3"] [WORKERS=16] prepare.sh DATA OUT      writes OUT/suiteN (episodes.json, pairs.json, receipt.json)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/common.sh"
(( $# == 2 )) || { sed -n '2,3p' "$0"; exit 2; }
data=$(absolute "$1") out=$(absolute "$2")
for suite in ${SUITES:-1 2 3}; do
  if [[ -f $out/suite$suite/receipt.json ]]; then echo "suite $suite prepared: $out/suite$suite"; continue; fi
  (cd "$OPTIC_ROOT" && "$IMOP_PY" -m imop_optic.prepare --suite "$suite" --data "$data" --output "$out/suite$suite" \
    --workers "${WORKERS:-16}")
done
