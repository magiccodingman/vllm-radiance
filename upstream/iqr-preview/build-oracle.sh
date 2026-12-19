#!/bin/bash
set -euo pipefail
root=${1:?supply pinned StillDeadcode checkout}
test "$(git -C "$root" rev-parse HEAD)" = 127f164786e107d2c93c7021d9711db1c06a4a43
c++ -std=c++20 -O2 -ffp-contract=off -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections \
 -I"$root/libr4d" -I"$root/kernelcommon" -I"$root/abi" -I"$root/libquant" -I"$root/plugin" -shared -Wl,--gc-sections,-z,defs \
 "$root/libquant/lq_grid.cpp" "$(dirname "$0")/tcq_oracle.cpp" "$(dirname "$0")/pack.cpp" -o "${2:?supply output .so}"
