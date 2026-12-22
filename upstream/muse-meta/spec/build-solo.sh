#!/usr/bin/env bash
# Standalone Muse TP1 only. For auto, use the engine produced by auto/build.sh.
set -euo pipefail
b=$(realpath "${1:?Builder plugin directory}")
src=$(realpath "${2:?matching standalone source}")
mode=${3:?shared, auto, short8, short2 or combined}
out=$(realpath -m "${4:?fresh output directory}")
here=$(cd "$(dirname "$0")" && pwd)
(cd "$src" && sha256sum -c "$here/auto/SHA256SUMS")
echo "1b6593267ba8db1a8c3232c23688f95b21dfced388b272bc33382f193fb4418d  $b/muse.cpp" | sha256sum -c -
echo "7bdf06027c929f11b66c217c140dd0adc63d2fb38ff4aaa8fb31d0ef6f2d1744  $b/include/arch/rad_linear.h" | sha256sum -c -
mkdir "$out"
cd "$out"
mkdir -p include/arch
cp "$b/include/arch/"{rad_linear,rad_block_dflash2}.h include/arch/
cmp include/arch/rad_block_dflash2.h "$src/arch/common/rad_block_dflash2.h"
cp "$b/muse.cpp" shared.cpp
patch -F0 --batch shared.cpp < "$here/shared.patch"
# TP2 shards the vocabulary. TP1 must own the complete head.
sed -i 's/dg.world != 2 ||/dg.world != 1 ||/;s/!Dflash2::head_sharded(dg))/Dflash2::head_sharded(dg) || Dflash2::head_rows(dg) != dg.n_vocab_all)/' shared.cpp
grep -q 'dg.world != 1 ||' shared.cpp
grep -q 'head_rows(dg) != dg.n_vocab_all' shared.cpp
extra=(-Iinclude)
source=shared.cpp
case "$mode" in
  shared) extra=() ;;
  auto)
    sed -n '/^--- a\/arch\/common\/rad_block_dflash2.h/,$p' "$here/auto/standalone.patch" |
      patch --batch -F0 include/arch/rad_block_dflash2.h ;;
  short2|short8)
    sed -i "/dc.short_block = o.short_block/a\    dc.short_rows = ${mode#short};" include/arch/rad_block_dflash2.h ;;
  combined)
    patch -F0 --batch -p1 < "$here/fp8.patch"
    extra+=(-Wl,-Bsymbolic)
    cp shared.cpp combined.cpp
    source=combined.cpp ;;
  *) exit 2 ;;
esac
g++ -std=c++20 -O2 -fPIC -shared "${extra[@]}" -I"$b" -I"$b/include" -I"$b/include/arch" \
  -I"$src/abi" -I"$src/arch/museglimmer" "$source" -o "solo-$mode.so"
sha256sum "solo-$mode.so"
