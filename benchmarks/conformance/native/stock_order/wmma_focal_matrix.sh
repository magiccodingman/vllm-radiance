#!/bin/bash
set -euo pipefail
lane=$1 name=$2 run=$3
captures="$run/$lane/captures"
trap 'rm -f "$captures/ie017-enabled" "$captures/ie020-wmma-enabled"' EXIT
panel() {
  sed "s/^cases=.*/cases=($*)/" "$run/stock-matrix.sh" >"$run/active-matrix.sh"
  bash "$run/active-matrix.sh" "$lane" "$name" "$run"
}
panel mixed-stock-trace solo-stock-trace
touch "$captures/ie017-enabled"
panel solo-candidate0-trace mixed-candidate0-trace
rm "$captures/ie017-enabled"
touch "$captures/ie020-wmma-enabled"
panel solo-gdn0-trace mixed-gdn0-trace
touch "$captures/ie017-enabled"
panel solo-combined0-trace mixed-combined0-trace mixed-combined1-trace solo-combined1-trace
