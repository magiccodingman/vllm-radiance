# syntax=docker/dockerfile:1.7
# vllm-radiance: vLLM/torch/triton/aiter stack for RDNA4 (gfx1201 / R9700), plus the radiance
# patches and kernels. Single multistage build on the official AMD ROCm image, in four stages:
#   1. builder    compile torch/triton/torchvision/aiter/vLLM from source into /wheels
#   2. rocmprune  cut the 19 GB ROCm tree down to this one GPU architecture
#   3. assemble   install the wheels, apply the patches, build libr4d
#   4. final      the release image: a clean Ubuntu with only the pruned ROCm and the venv
# No prebuilt component wheels and no checked-in binaries. The release image carries neither the
# build toolchain nor the wheels, which is most of the reason it is far smaller than the base.
#
# Candidate stack: AMD torch 2.13, AMD Triton 3.8, torchvision 0.28, AITER 0.1.26,
# stable vLLM 0.35, compiled for gfx1201 against ROCm 10.0.
# See docs/maintenance/V035_UPGRADE.md for migration status and pending gates.
ARG ROCM_BASE=rocm/dev-ubuntu-24.04:10.0.0-full@sha256:a90cf047f615abe70fbef83c64def0a2d549ef37a39c8ea545430aba4981b374
ARG GFX_ARCH=gfx1201
# The release stage starts from a clean distro image rather than the ROCm base, and COPYs in only
# the pruned ROCm tree plus the venv. Same Ubuntu release as the ROCm base (24.04), so the venv's
# interpreter (python 3.12.3) matches.
ARG RELEASE_BASE=ubuntu:24.04@sha256:a08e551cb33850e4740772b38217fc1796a66da2506d312abe51acda354ff061

# Component pins, in one place. Each is both the git tag that gets compiled and the version the
# resulting wheel reports, so `pip show`, `importlib.metadata`, and the startup banner all agree
# with what was actually built.
# Upgrade the compiler/runtime foundation together. Use AMD's release/2.13 source,
# the v0.33 AMD Triton pin and AITER release; do not substitute CUDA's torch 2.14.
# The historical 2.13 TP2 hang does not establish qualification for this new pair.
ARG TORCH_REPO=https://github.com/ROCm/pytorch.git
ARG TORCH_COMMIT=0e8e47fd5bb5cd734b6194b92e941075e932c925
ARG TORCH_VERSION=2.13.0
ARG TRITON_REPO=https://github.com/ROCm/triton.git
ARG TRITON_COMMIT=669b31acc1dd1b3fd93286afd5db67f65d9f7557
ARG TRITON_VERSION=3.8.0
ARG TORCHVISION_VERSION=0.28.0
ARG AITER_COMMIT=84077b3c0461dac1f0f3f8b9590a9282e2035a2f
ARG AITER_VERSION=0.1.26
# vLLM 0.35 requires Transformers >=5.16.1; pin its lower stable boundary. Pin the
# exact tested release so rebuilds cannot silently change model-loading or
# chat-template behavior.
ARG TRANSFORMERS_VERSION=5.18.0
# Structured-output qualification is specific to this grammar runtime. vLLM's
# broad compatible range must not silently change the regression surface.
ARG XGRAMMAR_VERSION=0.2.9
ARG FLYDSL_VERSION=0.4.0
# Stable vLLM 0.35 with native DFlash2; no DFlash source backport is applied.
# Pin the immutable tag target rather than resolving it
# during each build; VLLM_VERSION is the wheel stamp.
ARG VLLM_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914
ARG VLLM_VERSION=0.35.0
# rocm-bandwidth-test for the startup topology/bandwidth sweep. Pinned to the NEWEST tag that still
# has a plain CMakeLists: the rocm-7.x tags moved to a cmake framework that demands clang>=19 on PATH
# plus vendored boost/fmt/curl submodules, none of which this tool needs.
ARG RBT_VERSION=rocm-6.4.4
# Hand-written gfx1201 kernels. v0.5.0 retains the MXFP4 GDN overflow guards
# and adds the DFlash convolution plus BF16/W4A16/W4A8 decode kernels.
ARG R4D_REPO=https://codeberg.org/StillDeadcode/libr4d.git
ARG R4D_VERSION=0.5.0+rdna4.451b136
ARG R4D_COMMIT=e8de4bc1f3dbd608dcb8d3ffceb6b48acdf83bb7
ARG R4D_UPSTREAM_REPO=https://codeberg.org/StillDeadcode/radiance.git
ARG R4D_UPSTREAM_COMMIT=451b136874084650992668bed9e8662deb58de88

# =====================================================================================
# STAGE 1 builder: compile the stack from source into /wheels
# =====================================================================================
FROM ${ROCM_BASE} AS builder
ARG GFX_ARCH
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive \
    PYTORCH_ROCM_ARCH=${GFX_ARCH} \
    ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm \
    USE_ROCM=1 USE_CUDA=0 \
    MAX_JOBS=${BUILD_JOBS} CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS} \
    MAKEFLAGS=-j${BUILD_JOBS} CARGO_BUILD_JOBS=${BUILD_JOBS} \
    CCACHE_MAXSIZE=4G CCACHE_COMPRESS=1

# Build tooling the base dev image lacks (git/venv/pkg-config + the -dev packages torch's cmake
# probes: libdrm for rocm_smi, libnuma, libelf).
RUN apt-get update && apt-get install -y --no-install-recommends \
      git python3.12-venv build-essential patch ccache pkg-config \
      libdrm-dev libnuma-dev libelf-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/py
ENV PATH=/opt/py/bin:$PATH
# setuptools-scm is a build requirement of aiter and vLLM (both take their version from the git
# tag). --no-build-isolation means it is NOT auto-installed: without it here setuptools silently
# ignores `use_scm_version` and the wheel is stamped 0.0.0.
RUN pip install -U pip wheel setuptools "setuptools-scm>=8.0" "cmake<4" ninja pybind11 numpy \
      pyyaml typing_extensions cffi requests
# vLLM 0.35 builds its Python extensions with the pinned upstream Rust toolchain.
ARG RUST_VERSION=1.95.0
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup.sh \
    && sh /tmp/rustup.sh -y --profile minimal --default-toolchain ${RUST_VERSION} \
    && rm /tmp/rustup.sh
ENV PATH=/root/.cargo/bin:/opt/py/bin:$PATH
RUN mkdir -p /wheels

# --- torch (AOTriton off: its gfx1201 source-configure fails and vLLM never uses torch
#     SDPA-flash; USE_MAGMA=0: base has no magma) ---
ARG TORCH_REPO
ARG TORCH_COMMIT
ARG TORCH_VERSION
RUN --mount=type=cache,id=radiance-ccache-gfx1201,target=/root/.cache/ccache \
    mkdir -p /src/pytorch && cd /src/pytorch \
    && git init && git remote add origin ${TORCH_REPO} \
    && git fetch --depth 1 origin ${TORCH_COMMIT} \
    && git checkout --detach ${TORCH_COMMIT} \
    && test "$(git rev-parse HEAD)" = "${TORCH_COMMIT}" \
    && git submodule update --init --recursive --depth 1 \
    && pip install -r requirements.txt \
    && python tools/amd_build/build_amd.py \
    && USE_MAGMA=0 USE_MKLDNN=1 BUILD_TEST=0 USE_NCCL=1 USE_RCCL=1 \
       USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_AOTRITON=0 \
       CC=gcc-13 CXX=g++-13 \
       PYTORCH_BUILD_VERSION=${TORCH_VERSION}+rocm10.0 PYTORCH_BUILD_NUMBER=1 \
       python setup.py bdist_wheel \
    && cp dist/*.whl /wheels/ && pip install dist/*.whl && rm -rf /src/pytorch

# --- triton ---
ARG TRITON_REPO
ARG TRITON_COMMIT
RUN --mount=type=cache,id=radiance-ccache-gfx1201,target=/root/.cache/ccache \
    git clone --filter=blob:none --no-checkout ${TRITON_REPO} /src/triton \
    && cd /src/triton \
    && git checkout --detach ${TRITON_COMMIT} \
    && test "$(git rev-parse HEAD)" = "${TRITON_COMMIT}" \
    && TRITON_BUILD_PROTON=OFF pip wheel --no-build-isolation --no-deps . -w /wheels \
    && pip install /wheels/triton-*.whl && rm -rf /src/triton

# --- torchvision ---
# FORCE_CUDA=1 is REQUIRED: torchvision's BUILD_CUDA_SOURCES gates on torch.cuda.is_available(),
# which is false in `docker build` (no GPU) -> it picks CppExtension, where torch's build-time hipify
# double-compiles vision.cpp + vision_hip.cpp -> "multiple definition of vision::cuda_version()".
# FORCE_CUDA=1 forces CUDAExtension (correct hipify source replacement); hipcc needs no GPU to compile.
ARG TORCHVISION_VERSION
RUN --mount=type=cache,id=radiance-ccache-gfx1201,target=/root/.cache/ccache \
    git clone --depth 1 -b v${TORCHVISION_VERSION} https://github.com/pytorch/vision.git /src/vision \
    && cd /src/vision && FORCE_CUDA=1 USE_ROCM=1 pip wheel --no-build-isolation --no-deps . -w /wheels \
    && rm -rf /src/vision

# --- aiter (gfx1201; kernels JIT at runtime, PREBUILD_KERNELS=0) ---
# PRETEND_VERSION gives the exact release label to the detached commit.
ARG AITER_COMMIT
ARG AITER_VERSION
RUN git clone --filter=blob:none --no-checkout https://github.com/ROCm/aiter.git /src/aiter \
    && cd /src/aiter \
    && git checkout --detach ${AITER_COMMIT} \
    && test "$(git rev-parse HEAD)" = "${AITER_COMMIT}" \
    && git submodule update --init --recursive --depth 1 \
    && GPU_ARCHS=${GFX_ARCH} PREBUILD_KERNELS=0 AITER_USE_SYSTEM_TRITON=1 \
       SETUPTOOLS_SCM_PRETEND_VERSION=${AITER_VERSION} \
       pip wheel --no-build-isolation --no-deps . -w /wheels \
    && pip install /wheels/*aiter-*.whl && rm -rf /src/aiter

# --- vLLM, built against the torch above. use_existing_torch strips the torch/torchvision pins so
#     pip does not try to fetch them; the versions built above ARE the pinned ones, so this is now
#     just "use what we compiled", not an override.
#     setuptools-rust is a pyproject build requirement that --no-build-isolation does not install.
#     VLLM_VERSION_OVERRIDE pins the reported version to the tag: the tree is dirty (use_existing_torch
#     rewrites the requirements files) and shallow, so setuptools-scm would otherwise stamp the wheel
#     with a guessed next-release dev version plus the build date. ---
ARG VLLM_COMMIT
ARG VLLM_VERSION
COPY upstream/vllm-qwen4-v035/ /opt/upstream/vllm-qwen4-v035/
COPY upstream/vllm-qwen4-engram/ /opt/upstream/vllm-qwen4-engram/
RUN --mount=type=cache,id=radiance-ccache-gfx1201,target=/root/.cache/ccache \
    git init -q /src/vllm \
    && git -C /src/vllm fetch --depth=1 --no-tags https://github.com/vllm-project/vllm.git "${VLLM_COMMIT}" \
    && cd /src/vllm && git checkout --detach ${VLLM_COMMIT} \
    && test "$(git rev-parse HEAD)" = "${VLLM_COMMIT}" \
    && bash /opt/upstream/vllm-qwen4-v035/prepare.sh \
    && python tools/use_existing_torch.py --prefix \
    && pip install "setuptools-rust>=1.9.0" \
    && VLLM_TARGET_DEVICE=rocm VLLM_VERSION_OVERRIDE=${VLLM_VERSION} \
       pip wheel --no-build-isolation --no-deps . -w /wheels \
    && rm -rf /src/vllm
RUN ls -la /wheels

# --- rocm-bandwidth-test (the startup topology + bandwidth sweep) ---
# ARG is declared HERE, not in the stage's opening block: an ARG line is a cache-key instruction, so
# putting it up there would invalidate every layer below it -- including the PyTorch compile.
ARG RBT_VERSION
# Plain cmake against the HSA headers/libs the base image already ships; no extra build deps (the
# builder venv's pip cmake and the apt build-essential above cover it). The RUNPATH is REQUIRED:
# Include the current /opt/rocm/lib and the historical component layout in RUNPATH.
RUN git clone --depth 1 -b ${RBT_VERSION} https://github.com/ROCm/rocm_bandwidth_test.git /src/rbt \
    && cmake -S /src/rbt -B /src/rbt/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
         -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,/opt/rocm/core/lib:/opt/rocm/lib" \
    && cmake --build /src/rbt/build -j ${BUILD_JOBS} \
    && mkdir -p /artifacts && cp /src/rbt/build/rocm-bandwidth-test /artifacts/ \
    && rm -rf /src/rbt

# =====================================================================================
# STAGE 2 rocmprune: cut the ROCm tree down to this image's single GPU architecture
# =====================================================================================
# ~19 GB of the base is device code for GPUs this image cannot run on, plus link-time-only
# archives. Pruning has to happen in a stage that the release stage COPYs FROM: deleting files
# in a layer stacked on the base reclaims nothing, it only writes whiteouts. See prune_rocm.sh
# for what is kept and why (the runtime still has to compile: AITER JITs kernels on first use).
FROM ${ROCM_BASE} AS rocmprune
ARG GFX_ARCH
COPY prune_rocm.sh /tmp/prune_rocm.sh
RUN bash /tmp/prune_rocm.sh ${GFX_ARCH} && rm -f /tmp/prune_rocm.sh

# =====================================================================================
# STAGE 3 assemble: install the wheels and apply the patches and kernels
# =====================================================================================
# Runs on the FULL base because it needs the toolchain (hipcc, headers, static archives) to
# compile the HIP kernels. Only the resulting /opt/vllm venv is carried into the release image.
FROM ${ROCM_BASE} AS assemble
ARG GFX_ARCH
ARG TRANSFORMERS_VERSION
ARG XGRAMMAR_VERSION
ARG FLYDSL_VERSION
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12-venv git \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/vllm
RUN python3 -m venv /opt/vllm
ENV PATH=/opt/vllm/bin:$PATH
ENV SP=/opt/vllm/lib/python3.12/site-packages

# --- install the wheels ---
# torch/triton/vision/aiter with --no-deps so pip does not replace them; vLLM with its pure-python
# dependencies. amdsmi (the ROCm python bindings the base image ships) is required for vLLM's ROCm
# platform detection.
# AITER is installed without dependencies so it cannot replace the compiler
# stack. Restore its one version-pinned runtime dependency explicitly; vLLM
# supplies pandas/einops/psutil/ninja/packaging, and the later install adds
# pybind11 alongside the ROCm bindings.
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir -U pip wheel setuptools \
 && pip install --no-cache-dir --no-deps \
      /wheels/torch-*.whl /wheels/triton-*.whl /wheels/torchvision-*.whl /wheels/*aiter-*.whl \
 && pip install --no-cache-dir /wheels/vllm-*.whl \
      "transformers==${TRANSFORMERS_VERSION}" "xgrammar==${XGRAMMAR_VERSION}" \
 && pip install --no-cache-dir "flydsl==${FLYDSL_VERSION}" \
 && pip install --no-cache-dir /opt/rocm/share/amd_smi pillow pybind11 \
 && rm -rf /wheels /root/.cache

# RADIANCE_GFX_ARCH is what the gfx1201 patch and the banner read for the target arch (amdsmi's
# asic_info reports it empty on this card). It used to be called VLLM_ROCM_GCN_ARCH, which vLLM
# 0.26 flags as an unknown VLLM_* variable at startup; the old name is still honored.
ENV ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm HIP_PLATFORM=amd \
    VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=${GFX_ARCH} RADIANCE_GFX_ARCH=${GFX_ARCH} \
    HIP_ARCHITECTURES=${GFX_ARCH} AMDGPU_TARGETS=${GFX_ARCH} GPU_ARCHS=${GFX_ARCH} \
    SAFETENSORS_FAST_GPU=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_AUTOTUNING=1 \
    PYTHONDONTWRITEBYTECODE=1

# --- runtime modules and configs ---
# radiance_amdsmi.py and .pth: amdsmi init-order fix. amdsmi must init before HIP at site-init in
# every process, otherwise it enumerates 0 devices and platform detection fails.
COPY radiance_amdsmi.py radiance_amdsmi.pth \
     radiance_kernels.py radiance_vit_attn.py radiance_allreduce.py \
     radiance_draft.py radiance_draft_gpu.py radiance_drafthead.py radiance_gemm.py radiance_w4.py \
     radiance_r4d_attn.py radiance_gdn.py radiance_gdnmerge.py radiance_mxfp4.py radiance_nvfp4.py \
     radiance_arnq.py radiance_topk.py radiance_verifyhead.py radiance_kv_offload.py \
     radiance_kv_calibration.py radiance_tunableop.py ${SP}/
COPY fp8-configs/ ${SP}/vllm/model_executor/layers/quantization/utils/configs/
COPY moe-configs/ ${SP}/vllm/model_executor/layers/fused_moe/configs/
# AITER has no gfx1201 MXFP4 table. Its gfx1250 table selects an unsupported
# non-K dimension of 32, so install the measured WMMA-16 configurations.
COPY mxfp4-configs/gfx1201-GEMM-AFP4WFP4-N=17408-K=5120.json ${SP}/aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_afp4wfp4/GEMM-AFP4WFP4-N=17408-K=5120.json
COPY mxfp4-configs/gfx1201-GEMM-AFP4WFP4-N=5120-K=8704.json ${SP}/aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_afp4wfp4/GEMM-AFP4WFP4-N=5120-K=8704.json
COPY mxfp4-configs/gfx1201-GEMM-AFP4WFP4.json ${SP}/aiter/ops/triton/configs/gfx1201/triton/gemm/gemm_afp4wfp4/DEFAULT.json

# --- gfx1201 fixes and tuned-kernel patches ---
# Each patch edits a vLLM (or aiter/triton) source file in place and checks for source drift before
# writing. patch_gdn_wmma covers the solve_tril triangular block-inverse only; the gated-delta-net
# gram cast is handled in 0.26.0 upstream.
COPY patch_*.py install_radiance_hooks.py _patchlib.py /opt/patches/
RUN set -eu; cd /opt/patches; \
    for p in patch_gfx1201 patch_radiance_dispatch patch_skinny_gemm patch_unified_attention_lds \
             patch_gdn_wmma patch_gdn_aiter_prefill patch_preshuffle install_radiance_hooks \
             patch_mtp_loopbreak patch_qwen3_toolparse patch_from_json_filter \
             patch_dynamo_metrics patch_conv1d_blockn patch_r4d \
             patch_dflash_fused_kv_fp8 patch_dflash_quant_exclusions patch_dflash_w4 \
             patch_dflash_selector_topk patch_gdn_metadata \
             patch_topk_composite \
             patch_quark_mxfp4 patch_quark_mxfp4_moe patch_nvfp4_mxfp4 patch_quark_bf16_mtp patch_ar_maxbytes patch_ar_geometry \
             patch_kv_group_size patch_gdn_merge_inproj patch_dynwidth patch_verify_head \
             patch_kv_offload_registration patch_kv_offload_lifecycle patch_kv_offload_restore \
             patch_fp8_kv_sidecar \
             patch_qwen_open_object_schema patch_qwen_tool_grammar patch_xgrammar_request_whitespace \
             patch_chat_stream_tool_finish patch_completion_structured_reasoning patch_qwen4_runtime; do \
      echo "== applying $p =="; python "$p.py"; \
    done; \
    python -c "import ast,glob; [ast.parse(open(f).read()) for f in glob.glob('${SP}/radiance_*.py')]; print('radiance modules parse OK')"

# --- libr4d: the gfx1201 kernel library, compiled from immutable source ---
ARG R4D_REPO
ARG R4D_VERSION
ARG R4D_COMMIT
ARG R4D_UPSTREAM_REPO
ARG R4D_UPSTREAM_COMMIT
COPY tools/prepare_r4d.py /opt/patches/prepare_r4d.py
COPY r4d_radiance_extras.patch /opt/patches/
RUN git clone --filter=blob:none --no-checkout ${R4D_REPO} /src/libr4d \
 && cd /src/libr4d \
 && git checkout --detach ${R4D_COMMIT} \
 && test "$(git rev-parse HEAD)" = "${R4D_COMMIT}" \
 && git apply --check /opt/patches/r4d_radiance_extras.patch \
 && git apply /opt/patches/r4d_radiance_extras.patch \
 && git clone --filter=blob:none --no-checkout ${R4D_UPSTREAM_REPO} /src/radiance-maintained \
 && git -C /src/radiance-maintained checkout --detach ${R4D_UPSTREAM_COMMIT} \
 && test "$(git -C /src/radiance-maintained rev-parse HEAD)" = "${R4D_UPSTREAM_COMMIT}" \
 && python /opt/patches/prepare_r4d.py --legacy /src/libr4d --upstream /src/radiance-maintained \
      --version "${R4D_VERSION}" --upstream-commit "${R4D_UPSTREAM_COMMIT}" \
 && GFX_ARCH=${GFX_ARCH} JOBS=${BUILD_JOBS} OUT=${SP}/r4d.so ./build.sh \
 && mkdir -p /opt/radiance-notices/libr4d-maintained \
 && cp maintained/LICENSE maintained/NOTICE maintained-source-hashes.json /opt/radiance-notices/libr4d-maintained/ \
 && WANT=$(echo "${R4D_VERSION}" | sed 's/^v//') \
 && python -c "import sys, torch, r4d; assert r4d.__version__ == sys.argv[1]; assert hasattr(r4d, 'ar_oneshot_2rank_exact_nq'); print('r4d RX4', r4d.__version__, 'kernels', len(r4d.kernels()))" "$WANT" \
 && rm -rf /src/libr4d /src/radiance-maintained

# Native gfx1201 W4A8: packed MXFP4 weights, dynamic per-token FP8
# activations, and the RDNA4 fp8 WMMA instruction. It remains runtime opt-in
# and is inert for every non-Quark checkpoint.
COPY radiance_mxfp4_fp8.hip /opt/patches/
RUN INC=$(python -m pybind11 --includes); \
    hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=${GFX_ARCH} -Wno-unused-result \
      $INC /opt/patches/radiance_mxfp4_fp8.hip -o ${SP}/radiance_mxfp4_fp8.so \
 && python -c "import torch, radiance_mxfp4_fp8 as m; assert all(hasattr(m, n) for n in ('launch', 'launch_at', 'set_decode_scratch', 'launch_add_rms_quant', 'launch_silu_mul_quant', 'launch_gdn_norm_quant')); import radiance_mxfp4; assert hasattr(torch.ops.radiance, 'mxfp4_linear_pq'); print('radiance MXFP4 W4A8 RX5 extension and pre-quantized op OK')"

# --- strip debug symbols from the installed extensions (worth ~1 GB) ---
# These are release builds, but they still carry .debug_* sections that nothing reads at runtime.
# libr4d is excluded: it is tiny and carries device fatbins.
RUN find /opt/vllm -type f -name '*.so*' ! -name 'r4d.so' ! -name 'radiance_mxfp4_fp8.so' \
      -exec strip --strip-unneeded {} + 2>/dev/null || true; \
    find /opt/vllm -name '__pycache__' -type d -prune -exec rm -rf {} + || true; \
    echo "extensions stripped"

# =====================================================================================
# STAGE 4 final: the release image -- a clean Ubuntu with only what is needed to serve
# =====================================================================================
# Built by COPYing an allowlist rather than by inheriting the ROCm base, which is what makes the
# prune above pay: the release image never contains the 19 GB tree, the build toolchain, the
# wheels, or the patch sources. Only the pruned ROCm, the venv, and the entrypoint come across.
FROM ${RELEASE_BASE} AS final
ARG GFX_ARCH
ENV DEBIAN_FRONTEND=noninteractive
# ROCm vendors libdrm / numa / elf / sqlite / zlib / zstd (the librocm_sysdeps_* set),
# so the release image needs very little from the distro:
#   python3.12     the interpreter the /opt/vllm venv was built against (Ubuntu 24.04 ships 3.12.3)
#   libnuma-dev    rocSHMEM dlopen()s the UNVERSIONED libnuma.so, which only the -dev package ships
#   numactl        optional --numa-bind;  curl  the compose healthcheck runs it inside the container
#   g++            NOT optional: AITER JIT-compiles its kernels on FIRST USE, inside this image, and
#                  hipcc needs the C++ standard headers (and the same g++ major torch was built
#                  with). Without it every JIT build dies with "Could not find standard C++ header
#                  'cmath'", aiter's flag probes all fail (including --offload-arch), and the engine
#                  crashes. The build-time probe below is what keeps this honest.
#   python3.12-dev Python.h, for the pybind11 modules aiter JIT-builds
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3.12 python3.12-dev g++ libnuma-dev numactl curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# /opt/rocm is a symlink farm pointing through /etc/alternatives into core-<ver>, so both have to
# come across or nothing resolves. The pruned tree is stable across radiance releases, which keeps
# it a cached layer users do not re-download for every version bump.
COPY --from=rocmprune /opt/rocm /opt/rocm
COPY --from=rocmprune /etc/alternatives /etc/alternatives
COPY --from=assemble /opt/vllm /opt/vllm
COPY --from=assemble /opt/radiance-notices /opt/radiance-notices
COPY --from=builder /artifacts/rocm-bandwidth-test /usr/local/bin/rocm-bandwidth-test

# RADIANCE_GFX_ARCH is what the gfx1201 patch and the banner read for the target arch (amdsmi's
# asic_info reports it empty on this card). It used to be called VLLM_ROCM_GCN_ARCH, which vLLM
# 0.26 flags as an unknown VLLM_* variable at startup; the old name is still honored.
ENV VIRTUAL_ENV=/opt/vllm \
    PATH=/opt/vllm/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm HIP_PLATFORM=amd \
    VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=${GFX_ARCH} RADIANCE_GFX_ARCH=${GFX_ARCH} \
    HIP_ARCHITECTURES=${GFX_ARCH} AMDGPU_TARGETS=${GFX_ARCH} GPU_ARCHS=${GFX_ARCH} \
    SAFETENSORS_FAST_GPU=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_AUTOTUNING=1 \
    PYTHONDONTWRITEBYTECODE=1

# --- Radiance feature flags. RADIANCE_USE_R4D is the master switch for the hand-written
# gfx1201 library. The AITER attention/GDN knobs remain available as measured fallbacks. ---
ENV RADIANCE_USE_R4D=1 RADIANCE_USE_R4D_GDN=1 RADIANCE_R4D_REPORT=1 \
    RADIANCE_USE_R4D_AR=1 RADIANCE_USE_R4D_AR_QUANT=1 \
    RADIANCE_SKINNY_GEMM=1 RADIANCE_GDN_META=1 RADIANCE_GDN_MERGE_INPROJ=1 \
    RADIANCE_GDN_FUSED_UPDATE=1 RADIANCE_GDN_FUSED_MAX_ITEMS=32 \
    RADIANCE_TOPK_TRITON_MIN_ROWS=1 RADIANCE_TOPK_COMPOSITE=1 \
    RADIANCE_TOPK_COMPOSITE_KCAP=64 \
    RADIANCE_MXFP4=0 RADIANCE_MXFP4_W4A8=0 RADIANCE_MXFP4_W4A8_MIN_M=0 RADIANCE_QUARK_BF16_MTP=0 \
    RADIANCE_MXFP4_DECODE_MAX_M=64 RADIANCE_MXFP4_TN4_MIN_M=2048 \
    RADIANCE_MXFP4_EPIFAST=1 RADIANCE_MXFP4_WPERM=0 RADIANCE_MXFP4_DECODE_NT=0 \
    RADIANCE_MXFP4_A_TILED_MIN_M=0 RADIANCE_GDN_NORM_QUANT=0 RADIANCE_NORMQUANT_FUSION=0 \
    RADIANCE_MXFP4_HOIST_QUANT=0 RADIANCE_MXFP4_TRACED_QUANT=0 RADIANCE_FP8_STREAM=0 \
    RADIANCE_KV_GROUP_OPT=1 RADIANCE_AR_QNT=1024 RADIANCE_AR_QNB=96 \
    RADIANCE_PRESHUFFLE=1 RADIANCE_ATTN_TUNE=1 RADIANCE_FUSE_RMS_QUANT=1 \
    RADIANCE_DYNAMIC_DRAFT=1 RADIANCE_DRAFT_SCHEDULE=1:8,2:7,4:6,8:5,16:4 RADIANCE_DRAFT_TAU=0.28 \
    RADIANCE_DYNAMIC_WIDTH=1 RADIANCE_DYNW_MIN_BATCH=5 RADIANCE_DRAFT_RERANK=64 \
    RADIANCE_VERIFY_HEAD=1 R4D_ATTN_FP8=0 RADIANCE_FAST_DRAFT=0 RADIANCE_RUN_BWTEST=1

# Fail the build if the native stack does not import, or if a wheel reports a version that does not
# match the source it was built from (a silently mis-stamped wheel is how "aiter 0.0.0" shipped).
# Running this in the RELEASE stage also proves the allowlist above is complete: a library left
# behind by the prune or by the slim base shows up here as an ImportError, not in production.
# Kept GPU-free: no `import aiter` (it runs rocminfo) and no full `import vllm`; versions come from
# package metadata. R4D is imported after torch, which loads libamdhip64.
ARG AITER_VERSION
ARG VLLM_VERSION
ARG TORCH_VERSION
ARG TRITON_VERSION
ARG TORCHVISION_VERSION
RUN WANT_VLLM=${VLLM_VERSION} WANT_AITER=${AITER_VERSION} WANT_TORCH=${TORCH_VERSION} \
    WANT_TRITON=${TRITON_VERSION} WANT_VISION=${TORCHVISION_VERSION} \
    python -c 'import os, torch, vllm._C, amdsmi, importlib.metadata as m; import r4d, radiance_mxfp4_fp8; \
assert all(hasattr(radiance_mxfp4_fp8, n) for n in ("launch", "launch_at", "set_decode_scratch", "launch_add_rms_quant", "launch_silu_mul_quant", "launch_gdn_norm_quant")); assert hasattr(r4d, "ar_oneshot_2rank_exact_nq"); \
v, a, t, r, tv = m.version("vllm"), m.version("amd-aiter"), m.version("torch"), m.version("triton"), m.version("torchvision"); \
assert v.startswith(os.environ["WANT_VLLM"]), "vllm wheel reports " + v + ", built tag is " + os.environ["WANT_VLLM"]; \
assert a.startswith(os.environ["WANT_AITER"]), "aiter wheel reports " + a + ", built tag is " + os.environ["WANT_AITER"]; \
assert t.startswith(os.environ["WANT_TORCH"]), "torch wheel reports " + t; \
assert r.startswith(os.environ["WANT_TRITON"]), "triton wheel reports " + r; \
assert tv.startswith(os.environ["WANT_VISION"]), "torchvision wheel reports " + tv; \
print("stack OK | vllm", v, "| torch", torch.__version__, "| aiter", a, \
      "| torchvision", m.version("torchvision"), "| triton", m.version("triton"), "| r4d", r4d.__version__)' \
 && pip check

# The release image must still be able to COMPILE. AITER JIT-builds its kernels on first use, as a
# pybind11 HIP extension, so the shipped image needs hipcc AND the C++ standard headers AND Python.h.
# `hipcc --version` does not prove any of that -- it passes on an image whose JIT is broken, which is
# exactly how a slim release stage shipped with no libstdc++ headers. This mirrors aiter's real
# compile: build a pybind11 HIP module that includes <cmath>, then import it and call into it.
# torch is imported first because that is what pulls libamdhip64 into the process -- a bare HIP
# extension cannot resolve it on its own (no ROCm entry in ld.so.conf), here or in any prior release.
RUN printf '%s\n' \
      '#include <hip/hip_runtime.h>' \
      '#include <cmath>' \
      '#include <pybind11/pybind11.h>' \
      '__global__ void k(float* o) { o[threadIdx.x] = 1.0f; }' \
      'PYBIND11_MODULE(_jit_probe, m) { m.def("f", [](double x) { return std::sqrt(x); }); }' \
      > /tmp/_jit_probe.hip \
 && hipcc -O3 -fPIC -shared -std=c++20 --offload-arch=${GFX_ARCH} \
      $(python -m pybind11 --includes) /tmp/_jit_probe.hip -o /tmp/_jit_probe.so \
 && python -c "import torch, sys; sys.path.insert(0, '/tmp'); import _jit_probe; assert _jit_probe.f(4.0) == 2.0" \
 && rm -f /tmp/_jit_probe.hip /tmp/_jit_probe.so \
 && echo "runtime JIT toolchain OK (hipcc + libstdc++ headers + Python.h + pybind11)"

ARG RADIANCE_VERSION=1.2.0-rc1.vllm0.35.0
ENV RADIANCE_VERSION=${RADIANCE_VERSION}
# Portable, opt-in ABI 54 source kit, isolated from the vLLM entrypoint.
COPY upstream/standalone-214/ /opt/radiance-kit/upstream/standalone-214/
COPY upstream/qad-iqr/compose.py upstream/qad-iqr/grids.py upstream/qad-iqr/projection.inc upstream/qad-iqr/museqad.hip upstream/qad-iqr/test_partition.cpp upstream/qad-iqr/trellis_partition.h /opt/radiance-kit/upstream/qad-iqr/
COPY upstream/muse-meta/pins.json upstream/muse-meta/build_head.py upstream/muse-meta/efficient_head.hip /opt/radiance-kit/upstream/muse-meta/
COPY upstream/muse-meta/spec/auto/muse_policy.h upstream/muse-meta/spec/auto/test_policy.cpp /opt/radiance-kit/upstream/muse-meta/spec/auto/
COPY tools/muse_vision.py tools/performance.py tools/efficient214.py /opt/radiance-kit/tools/
COPY performance/registry.yaml /opt/radiance-kit/performance/
COPY VERSION /opt/radiance_version
# Dormant worker-extension RPCs for explicit localhost-only qualification.
# Not imported or enabled during normal serving.
COPY radiance_platform_probe.py /opt/vllm/lib/python3.12/site-packages/
COPY radiance_preamble.py /opt/radiance_preamble.py
COPY radiance_entrypoint.sh /opt/radiance_entrypoint.sh
RUN chmod +x /opt/radiance_entrypoint.sh
ENTRYPOINT ["/opt/radiance_entrypoint.sh"]
