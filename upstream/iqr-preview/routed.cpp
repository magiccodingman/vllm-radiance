// TP1/TP2 adapter for the v2.11 libr4d ABI. All storage belongs to the caller.
#include "rad_abi.h"

template<int TP> static int64_t routed_impl(RadLaunchFn quant, RadLaunchFn gemm,
    int64_t (*scratch)(const RadArgs*), RadStream stream, void** ptr,
    int m, int k, int experts, int top, uint32_t w, uint32_t s,
    void* work, int64_t capacity) {
    if (!quant || !gemm || !scratch || !ptr || m < 1 || m > 65536 ||
        (k != 512 / TP && k != 2048) || experts < 2 || experts > 256 ||
        experts % 2 || top < 1 || top > 8) return -1;
    const int n = k == 2048 ? 1024 / TP : 2048;
    const int rows = m * top;
    auto matrix = [&](int i, uint32_t dtype, int r, int c) {
        RadTensor t{};
        t.data = ptr[i]; t.dtype = dtype; t.rank = 2;
        t.shape[0] = r; t.shape[1] = c;
        t.stride[0] = c; t.stride[1] = 1;
        return t;
    };
    auto table = [&](int i, uint32_t dtype) {
        RadTensor t = matrix(i,dtype,experts/2,1);
        t.rank = 3; t.shape[2] = 1; t.stride[0] = 0; t.stride[2] = 1;
        return t;
    };
    RadTensor t[] = {matrix(0,RAD_I8,m,k),matrix(1,RAD_F32,m,k/128),
        table(2,w),table(3,s),matrix(4,RAD_I32,1,rows),
        matrix(5,RAD_I32,1,experts+1),table(6,w),table(7,s),
        matrix(8,RAD_BF16,rows,n)};
    RadParam p[] = {RAD_INT("M",m),RAD_INT("N",n),RAD_INT("K",k),
        RAD_INT("n_expert",experts),RAD_INT("top_k",top),RAD_INT("group",128),
        RAD_STR("a_order",k!=2048?"sorted":"token")};
    RadArgs a{t,9,p,7,work,capacity,nullptr,0,1,-1,0};
    int64_t need = scratch(&a);
    if (capacity == -1) return need;
    if (need < 0 || capacity < need || (need && !work)) return -2;
    RadTensor qt[] = {matrix(9,RAD_BF16,m,k),t[0],t[1]};
    RadArgs qa{qt,3,p,7,nullptr,0,nullptr,0,1,-1,0};
    int rc = quant(&qa,stream);
    if (rc != RAD_OK) return -1000-rc;
    return gemm(&a,stream);
}

extern "C" int64_t routed(RadLaunchFn quant, RadLaunchFn gemm,
    int64_t (*scratch)(const RadArgs*), RadStream stream, void** ptr,
    int m, int k, int experts, int top, uint32_t w, uint32_t s,
    void* work, int64_t capacity) {
    return routed_impl<1>(quant, gemm, scratch, stream, ptr, m, k, experts, top, w, s, work, capacity);
}

extern "C" int64_t routed_tp2(RadLaunchFn quant, RadLaunchFn gemm,
    int64_t (*scratch)(const RadArgs*), RadStream stream, void** ptr,
    int m, int k, int experts, int top, uint32_t w, uint32_t s,
    void* work, int64_t capacity) {
    return routed_impl<2>(quant, gemm, scratch, stream, ptr, m, k, experts, top, w, s, work, capacity);
}
