#!/usr/bin/env bash
# Fresh source stage only. Leave the independent historical recipe intact.
set -euo pipefail
payload=$(cd -- "$(dirname -- "$0")" && pwd)
original="$payload/../vllm-qwen4-engram"
test "$(git rev-parse HEAD)" = 4cc0dd4cb95e7cbe783e2532778520cfda95b914
test -z "$(git status --porcelain)"
(
    cd "$payload"
    sha256sum -c <<'HASHES'
8a53119626f72ba0d8d9672e3798537d8f4cb7a307b4db8c67ec3db8d136a705  host-table.patch
833c43b1e4d06a14b092ea78916896a109fde2eb04ec3aa7e3ce80d2978e225a  rocm-host-table.patch
a80a546d9926102e6f0b7c416c80bffffde5a6611cfbcbd7a291503f80fd5d18  qwen4-moe.patch
d9d21eef8db1233637ccd5443082db845021bec0e27ce9ddc59b6c8a0c729cda  ../vllm-qwen4-engram/rocm-direct-reader.patch
d5bba43803a77b227f5e6a9885bf298ec4b2ef146770663403d1b1da944aafd3  ../vllm-qwen4-engram/rocm-dflash2-taps.patch
HASHES
)
git apply --index "$payload/qwen4-moe.patch"
git apply --index "$original/rocm-direct-reader.patch"
git apply --index "$original/rocm-dflash2-taps.patch"
git apply --index "$payload/host-table.patch"
git apply --index "$payload/rocm-host-table.patch"
sha256sum -c <<'HASHES'
92d9222a09c9671918b8bf3da8a79299733fe6c2cc0ef98c191a1b3a0490e8b2  vllm/models/qwen4_exp/common/ngram_embedding.py
425e445ad6cc92a57ae803e2e45ee3361d4c58e2b8c1772564aa614432e2bb74  vllm/models/qwen4_exp/nvidia/ngram_embedding.py
151940fe2b2d9c9a4cc5db800b9832c0016de30ff66013e88357daa3b43f63de  vllm/models/qwen4_exp/amd/model.py
042c47116e908da8bd434cb88a0245a6f153ea85a7a92d4cbce88e27c8b706dd  vllm/model_executor/models/config.py
HASHES
test "$(git write-tree)" = fc87a1e36039e9e523ee27ed0160a5d24e76f017
