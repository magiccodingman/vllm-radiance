// Adapter to StillDeadcode v2.11 fragment layouts and INT8 GEMMs.
#include "rad_abi.h"
#include <cstring>

static RadTensor matrix(void* data, uint32_t dtype, int rows, int cols) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    t.stride[0] = cols;
    t.stride[1] = 1;
    return t;
}

extern "C" int dense_pack(RadRelayoutFn pack, const void* descriptor, int rotated,
                          int n, int k, int scale, void* src, void* dst) {
    if (!pack || !descriptor || !src || !dst || n <= 0 || k <= 0 || n % 128 ||
        k % 128 || (scale != 0 && scale != 1)) return -1;
    RadEncoding enc{};
    static_assert(sizeof enc == 568);
    std::memcpy(&enc, descriptor, sizeof enc);
    RadParam p[] = {RAD_INT("N", n), RAD_INT("K", k),
                    RAD_STR("dtype", rotated ? "i8a8h" : "i8a8")};
    auto t = matrix(src, scale ? RAD_BF16 : RAD_I8, n, scale ? k/128 : k);
    return pack(p, 3, 2+scale, &enc, &scale, &t, 1, dst,
                int64_t(n)*k/(scale ? 64 : 1));
}

extern "C" int64_t dense_apply(RadLaunchFn quant, RadLaunchFn gemm,
                              int64_t (*scratch)(const RadArgs*), RadStream stream,
                              void** ptr, int m, int n, int k, void* work, int64_t capacity) {
    if (!ptr || !quant || !gemm || !scratch || m < 1 || m > 8192 ||
        n <= 0 || n % 128 || k <= 0 || k % 128) return -1;
    RadTensor t[] = {matrix(ptr[0],RAD_I8,m,k), matrix(ptr[1],RAD_F32,m,k/128),
                     matrix(ptr[2],RAD_I8,n,k), matrix(ptr[3],RAD_BF16,n,k/128),
                     matrix(ptr[4],RAD_BF16,m,n)};
    RadParam p[] = {RAD_INT("M",m),RAD_INT("N",n),RAD_INT("K",k),RAD_INT("group",128)};
    RadArgs a{t,5,p,4,work,capacity,nullptr,0,1,-1,0};
    int64_t need = scratch(&a);
    if (capacity == -1) return need;
    if (need < 0 || need > capacity || (need && !work)) return -2;
    RadTensor qt[] = {matrix(ptr[5],RAD_BF16,m,k), t[0], t[1]};
    RadArgs qa{qt,3,p,4,nullptr,0,nullptr,0,1,-1,0};
    int rc = quant(&qa, stream);
    if (rc != RAD_OK) return -1000-rc;
    return gemm(&a, stream);
}
