"""Generate a standalone gfx1201 test of the exact writer and compare against NumPy."""

import sys
from pathlib import Path

import numpy as np


def generate():
    src = Path("live/src/libgeneric")

    def extract(name, start):
        s = (src / name).read_text()
        a = s.index(start)
        return s[a : s.index("\n}", a) + 2]

    writer = extract("gen_qkv_norm_rope.hip", "template <uint32_t HD, int KV>")
    wave = extract("gen_common.h", "__device__ __forceinline__ float gen_wave_max32(")
    print(
        """#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
constexpr int kWave=32;
__device__ uint32_t gen_f32_to_e4m3(float);
__device__ float bf2f(uint16_t x) {return __builtin_bit_cast(float, ((uint32_t)x)<<16);}
"""
        + wave
        + "\n"
        + writer
        + """
__global__ void run(uint8_t* dst,uint16_t* src){
 const size_t n=blockIdx.x;
 kv_put<128,4>(dst,n*160,src+n*256,1,n*160+128);
 kv_put<128,4>(dst,n*160+64,src+n*256+128,1,n*160+144);
}
#define OK(x) if ((x)!=hipSuccess) return 1
int main(){
 constexpr size_t n=1024;
 uint16_t* src; uint8_t* dst;
 OK(hipMallocManaged(&src,n*512));
 OK(hipMallocManaged(&dst,n*160));
 if(fread(src,512,n,stdin)!=n)return 2;
 run<<<n,128>>>(dst,src);
 OK(hipDeviceSynchronize());
 return fwrite(dst,160,n,stdout)==n ? 0:3;
}"""
    )


def reference():
    x = np.random.default_rng(36).normal(size=(1024, 2, 4, 32)).astype("f")
    x[0] = 0
    x[1] = 1
    x[2] = -3
    x[3] = np.linspace(-2, 3, 32)
    x[4] *= 1e-6
    b = (x.view("uint32") >> 16).astype("uint16")
    b.tofile("check.in")
    x = (b.astype("uint32") << 16).view("f")
    lo = x.min(axis=-1, keepdims=True)
    hi = x.max(axis=-1, keepdims=True)
    s = np.maximum(np.where(hi > lo, hi - lo, abs(hi)) / 15, 2**-24).astype("e")
    off = (lo / s.astype("f")).astype("e")
    q = np.clip(np.rint(x / s.astype("f") - off.astype("f")), 0, 15).astype("uint8")
    codes = q[..., ::2] | (q[..., 1::2] << 4)
    meta = np.concatenate([s, off], -1).view("uint8")
    ref = np.concatenate([codes.reshape(1024, 128), meta.reshape(1024, 32)], -1)
    if Path("check.bin").exists():
        out = np.fromfile("check.bin", "uint8").reshape(1024, 160)
        diff = np.argwhere(out != ref)
        print("byte mismatches", len(diff), "of", ref.size, diff[:10].tolist())
        assert not len(diff)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        generate()
    else:
        reference()
