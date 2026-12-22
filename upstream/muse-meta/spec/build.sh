#!/usr/bin/env bash
# Build only in a fresh research directory. Never edit installed plugins.
set -euo pipefail
base=${1:?path to Builder plugin build directory}
src=${2:?path to matching standalone source}
mode=${3:?fp8, shared, temp, combined, chained, short2, short8 or rep}
out=${4:?new output directory}
here=$(cd "$(dirname "$0")" && pwd)
case "$mode" in fp8|shared|rep|temp|combined|short2|short8|chained) ;; *) exit 2 ;; esac
echo "1b6593267ba8db1a8c3232c23688f95b21dfced388b272bc33382f193fb4418d  $base/muse.cpp" | sha256sum -c -
echo "7bdf06027c929f11b66c217c140dd0adc63d2fb38ff4aaa8fb31d0ef6f2d1744  $base/include/arch/rad_linear.h" | sha256sum -c -
mkdir "$out"
cp -RL "$base"/{muse.cpp,trellis_partition.h,include} "$out/"
variant=$mode
if [[ $mode == short[28] || $mode == chained ]]; then mode=shared; fi
if [[ "$mode" == combined ]]; then
  patch --batch -d "$out" -p1 < "$here/shared.patch"
  mode=fp8
fi
patch --batch -d "$out" -p1 < "$here/$mode.patch"
if [[ $variant == short[28] ]]; then
  header="$out/include/arch/rad_block_dflash2.h"
  echo "e53dc1a755862cb7ff08dc46443afd53b8363cba91a9d94d6e4cb5c5b4007427  $header" | sha256sum -c -
  sed -i "/dc.short_block = o.short_block/a\\    dc.short_rows = ${variant#short};" "$header"
elif [[ $variant == chained ]]; then
  sed -i '/out->draft_depth = bs > 1/i\        out->chain_pays = RAD_CHAIN_SPEC;' "$out/muse.cpp"
fi
extra=()
if [[ "$mode" == fp8 ]]; then extra+=(-Wl,-Bsymbolic); fi
g++ -std=c++20 -O2 -fPIC -shared "${extra[@]}" -I"$out/include" -I"$src/abi" \
  -I"$src/arch/museglimmer" "$out/muse.cpp" -o "$out/museglimmer.so"
