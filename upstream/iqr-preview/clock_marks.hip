// Derived measurements only. One ordered marker per selected graph boundary.
#include <hip/hip_runtime.h>
__global__ void record_tick(long long* ptr) {
    *ptr = wall_clock64();
}
extern "C" int tick(long long* out, hipStream_t stream) {
    record_tick<<<1, 1, 0, stream>>>(out);
    return hipGetLastError();
}
extern "C" int khz() {
    int device = -1, value = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&value, hipDeviceAttributeWallClockRate, device) != hipSuccess)
        return -1;
    return value;
}
