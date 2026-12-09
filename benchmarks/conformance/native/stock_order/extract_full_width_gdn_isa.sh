#!/usr/bin/env bash
# Run inside the pinned ROCm image with the trace receipt mounted at /evidence.
set -euo pipefail
base=/usr/local/lib/python3.14/dist-packages
obj=$base/_rocm_sdk_libraries/lib/hipblaslt/library/gfx1201/TensileLibrary_BB_BB_HA_Bias_SAB_SCD_SAV_UA_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.co
bin=$base/_rocm_sdk_core/lib/llvm/bin
sha256sum "$obj" > /evidence/code-object.sha256
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
"$bin/clang-offload-bundler" -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx1201 -input="$obj" -output="$tmp"
sha256sum "$tmp" | cut -d " " -f 1 > /evidence/elf.sha256
obj="$tmp"
for width in 1 4; do
  symbol=$(WIDTH="$width" python3 -c 'import json,os; data=json.load(open("/evidence/renderD128.json")); print(next(x for x in data["observations"] if x["rows"]==int(os.environ["WIDTH"]))["kernel_symbols"][0].removesuffix(".kd"))')
  "$bin/llvm-nm" --defined-only --print-size "$obj" | awk -v symbol="$symbol" '$NF==symbol' > "/evidence/m${width}-symbol.txt"
  test "$(wc -l < "/evidence/m${width}-symbol.txt")" = 1
  read -r address _ < "/evidence/m${width}-symbol.txt"
  next=$("$bin/llvm-nm" --defined-only --numeric-sort "$obj" | awk -v start="$address" '$2 == "T" && ("x" $1) > ("x" start) {if (!found++) print $1}' )
  test -n "$next"
  "$bin/llvm-objdump" -d --mcpu=gfx1201 --start-address="0x$address" --stop-address="0x$next" "$obj" > "/evidence/m${width}-isa.txt"
  grep -q "s_endpgm" "/evidence/m${width}-isa.txt"
done
