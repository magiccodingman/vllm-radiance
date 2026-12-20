// Thin TP1 launch bridge to the existing StillDeadcode 127f1647 libr4d ABI.
// No HIP context, memory, events, or weights are owned by this bridge.
#include "rad_abi.h"

static RadTensor matrix(void *ptr, uint32_t type, int rows, int cols) {
    RadTensor t{};
    t.data = ptr;
    t.dtype = type;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = t.stride[0] = cols;
    t.stride[1] = 1;
    return t;
}

extern "C" int scatter8(RadLaunchFn launch, int64_t (*scratch)(const RadArgs*),
                         RadStream stream, void **ptr, int rows, int64_t capacity) {
    if (!launch || !scratch || !ptr || rows < 1 || rows > 8192) return -1;
    for (int i = 0; i < 5; ++i) if (!ptr[i]) return -2;
    RadTensor t[] = {matrix(ptr[0], RAD_I32, rows, 8),
                     matrix(ptr[1], RAD_I32, rows, 8),
                     matrix(ptr[2], RAD_I32, 1, 257),
                     matrix(ptr[3], RAD_I32, 1, 256),
                     matrix(ptr[4], RAD_I32, rows, 8)};
    RadParam p[] = {RAD_INT("M", rows), RAD_INT("top_k", 8), RAD_INT("n_expert", 256)};
    RadArgs a{t, 5, p, 3, ptr[5], capacity, nullptr, 0, 1, -1, 0};
    int64_t need = scratch(&a);
    if (need < 0 || need > capacity || (need && !ptr[5])) return -3;
    return launch(&a, stream);
}

extern "C" int gather8(RadLaunchFn launch, RadStream stream, void **ptr, int rows) {
    if (!launch || !ptr || rows < 1 || rows > 8192) return -1;
    for (int i = 0; i < 4; ++i) if (!ptr[i]) return -2;
    RadTensor t[] = {matrix(ptr[0], RAD_BF16, 8 * rows, 2048),
                     matrix(ptr[1], RAD_F32, rows, 8),
                     matrix(ptr[2], RAD_I32, rows, 8),
                     {}, {}, matrix(ptr[3], RAD_BF16, rows, 2048)};
    RadParam p[] = {RAD_INT("M", rows), RAD_INT("top_k", 8), RAD_INT("n", 2048)};
    RadArgs a{t, 6, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0};
    return launch(&a, stream);
}
