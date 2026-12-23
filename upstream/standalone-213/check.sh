#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
cd "${1:?prepared directory}"
sed 's|../arch/museglimmer/museglimmer.cpp|shared.cpp|; /^RAD_TEST_MAIN()/d' src/tests/museglimmer_test.cpp > witness.cpp
cat "$kit/check.inc" >> witness.cpp
echo 'RAD_TEST_MAIN()' >> witness.cpp
g++ -std=c++20 -O0 -Iprivate -Iinclude -Isrc/arch/common -Isrc/abi -Isrc/core \
    -Isrc/arch/museglimmer -Isrc/tests witness.cpp src/core/util/rad_util.cpp -o witness
./witness efficient_213
