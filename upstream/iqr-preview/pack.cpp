// Host-only adapter to the same layout implementation as libr4d, using its
// scalar path so the offline loader can run without HIP or CPUID dispatch.
#include "r4d_args.h"
#include "r4d_iqr.h"
#include "r4d_enc.h"
#define RAD_IQR_PFX r4d
#define RAD_IQR_UPFX R4D
#define RAD_IQR_TAG_PFX "r4d"
#define RAD_IQR_USE_HSIMD_PAR 0
#define RAD_IQR_WITH_VOCAB 0
#define RAD_IQR_HALO_EMBED_CHECK 0
#include "rad_iqr_layout.h"

// Plane order and descriptor are authenticated by radiance_iqr.index.
extern "C" __attribute__((visibility("default")))
int pack_iq5(const void *enc, size_t size, void *const *data, const int64_t *lengths,
             int n, int k, int op, uint32_t *dtype, int64_t *bytes, void *dst) {
    if (!enc || size != sizeof(RadEncoding) || !data || !lengths || !dtype || !bytes ||
        !(op == 2 || op == 3) ||
        !(((n == 1024 || n == 512) && k == 2048) ||
          (n == 2048 && (k == 512 || k == 256)))) return RAD_E_INVAL;
    RadEncoding e{};
    std::memcpy(&e, enc, size);
    if (e.n_planes != 5) return RAD_E_INVAL;
    const RadParam p[] = {RAD_INT("N", n), RAD_INT("K", k), RAD_STR("dtype", "i8a8h")};
    const int64_t lens[] = {n*k*5/8,n*4,65536,8,k/32};
    const int idx[] = {0,2,3,1,4};
    const int *sel = idx + (op == 2 ? 0 : 3);
    const int count = op == 2 ? 3 : 2;
    RadTensor planes[3]{};
    for (int j = 0; j < count; ++j) {
        int i = sel[j];
        if (!data[i] || lengths[i] != lens[i]) return RAD_E_SHAPE;
        auto &t = planes[j];
        t.data = data[i];
        t.rank = 2;
        t.dtype = e.plane[i].dtype;
        t.shape[0] = i < 2 ? n : (i == 2 ? 65536 : 1);
        t.shape[1] = i == 0 ? k : i == 4 ? k/128 : i == 3 ? 2 : 1;
        t.stride[0] = t.shape[1];
        t.stride[1] = 1;
    }
    RadLayout layout{};
    int rc = r4d_rad_layout_iqr(p,3,op,&e,sel,planes,count,&layout);
    if (rc != RAD_OK) return rc;
    *dtype = layout.dtype;
    if (!dst) { *bytes = layout.bytes; return RAD_OK; }
    if (*bytes != layout.bytes) return RAD_E_SHAPE;
    return r4d_rad_relayout_iqr(p,3,op,&e,sel,planes,count,dst,*bytes);
}
