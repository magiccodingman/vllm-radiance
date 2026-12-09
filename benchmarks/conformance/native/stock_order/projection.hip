// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Dot2 and lane reduction adapted from vLLM csrc/rocm/skinny_gemms.cuh.
// Each wave owns two output columns for one activation row.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

namespace {
constexpr int waves_per_block = 8;

__device__ __forceinline__ float dot2(float sum, unsigned a, unsigned b) {
  asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(sum) : "v"(a), "v"(b));
  return sum;
}

__device__ __forceinline__ float reduce(float v) {
  v += __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(v, 0x112, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(v, 0x111, 0xf, 0xf, true);
  return v + __shfl_xor(v, 16, 32);
}

template<int k_width, int output_width>
__global__ __launch_bounds__(waves_per_block * 32)
void project(const uint4* x, const uint4* weight, __hip_bfloat16* out) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int col = 2 * (blockIdx.y * waves_per_block + threadIdx.y);
  const auto* a = x + row * (k_width / 8);
  const auto* w0 = weight + col * (k_width / 8);
  const auto* w1 = w0 + k_width / 8;
  float sum0 = 0, sum1 = 0;
  for (int pos = lane; pos < k_width / 8; pos += 32) {
    const uint4 u = a[pos], v0 = w0[pos], v1 = w1[pos];
    sum0 = dot2(sum0, u.x, v0.x);
    sum1 = dot2(sum1, u.x, v1.x);
    sum0 = dot2(sum0, u.y, v0.y);
    sum1 = dot2(sum1, u.y, v1.y);
    sum0 = dot2(sum0, u.z, v0.z);
    sum1 = dot2(sum1, u.z, v1.z);
    sum0 = dot2(sum0, u.w, v0.w);
    sum1 = dot2(sum1, u.w, v1.w);
  }
  sum0 = reduce(sum0);
  sum1 = reduce(sum1);
  if (lane == 31) {
    out[row * output_width + col] = __float2bfloat16(sum0);
    out[row * output_width + col + 1] = __float2bfloat16(sum1);
  }
}
}  // namespace

template<int k_width, int output_width>
int launch(
    const void* x, const void* weight, void* out, int rows, hipStream_t stream) {
  if (rows < 1 || rows > 4352 || x == nullptr || weight == nullptr || out == nullptr)
    return hipErrorInvalidValue;
  const dim3 grid(rows, output_width / (2 * waves_per_block));
  const dim3 block(32, waves_per_block);
  project<k_width, output_width><<<grid, block, 0, stream>>>(static_cast<const uint4*>(x),
      static_cast<const uint4*>(weight), static_cast<__hip_bfloat16*>(out));
  return hipGetLastError();
}

extern "C" int radiance_stock_order(
    const void* x, const void* weight, void* out, int rows, hipStream_t stream) {
  return launch<8192, 256>(x, weight, out, rows, stream);
}

extern "C" int radiance_gdn_stock_order(
    const void* x, const void* weight, void* out, int rows, hipStream_t stream) {
  return launch<2048, 2048>(x, weight, out, rows, stream);
}

extern "C" int radiance_shared_gate_order(
    const void* x, const void* weight, void* out, int rows, hipStream_t stream) {
  return launch<2048, 512>(x, weight, out, rows, stream);
}
