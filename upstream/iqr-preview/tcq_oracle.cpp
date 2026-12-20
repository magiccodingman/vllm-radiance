// CPU reference bridge to the pinned StillDeadcode libquant implementation.
#include "lq_grid.h"
#include "rad_format.h"
#include <cstring>

extern "C" __attribute__((visibility("default"))) int decode_run(const void *enc, size_t size, const void *const *planes,
                          int rows, int cols, int row, float *output) {
    if (size != sizeof(RadEncoding) || !enc || !planes || !output ||
        row < 0 || row % 128 || row + 128 > rows ||
        !((rows == 1024 && cols == 2048) || (rows == 2048 && cols == 512)))
        return -1;
    RadEncoding descriptor{};
    std::memcpy(&descriptor, enc, size);
    return lq::grid_tcq_decode(&descriptor, rows, cols, planes, row, 128, output);
}
