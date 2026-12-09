#!/bin/bash
set -euo pipefail
lane=$1 name=$2 run=$3
captures="$run/$lane/captures"
trap 'rm -f "$captures/ie017-enabled" "$captures/ie020-wmma-enabled" "$captures/ie021-screen" "$captures/ie021-qualified.json"' EXIT
panel() {
  sed "s/^cases=.*/cases=($*)/" "$run/stock-matrix.sh" >"$run/active-matrix.sh"
  bash "$run/active-matrix.sh" "$lane" "$name" "$run"
}
panel mixed-stock-trace solo-stock-trace
touch "$captures/ie017-enabled"
panel solo-candidate0-trace mixed-candidate0-trace
touch "$captures/ie020-wmma-enabled" "$captures/ie021-screen"
panel solo-combined0-trace mixed-combined0-trace
rm "$captures/ie020-wmma-enabled" "$captures/ie021-screen"
python3 - "$run" <<'PY'
from pathlib import Path
import sys
r=Path(sys.argv[1])
(r/"screen-ready").touch()
PY
deadline=$((SECONDS+180))
until test -e "$run/assessment-ready"; do
  test "$SECONDS" -lt "$deadline"
  sleep 3
done
rm "$captures/ie017-enabled"
mv "$run/qualified.json" "$captures/ie021-qualified.json"
panel solo-combined1-trace mixed-combined1-trace
touch "$captures/ie017-enabled"
panel solo-family-trace mixed-family-trace solo-family-repeat-trace mixed-family-repeat-trace
