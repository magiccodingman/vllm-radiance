// Opt-in host adapter for StillDeadcode 127f1647 shared INT8 gate/down.
#include "rad_abi.h"

static RadTensor plane(void *data, uint32_t type, int m, int k) {
    RadTensor t{};
    t.data = data; t.dtype = type; t.rank = 2;
    t.shape[0] = m; t.shape[1] = t.stride[0] = k; t.stride[1] = 1;
    return t;
}

using Scratch = int64_t (*)(const RadArgs*);
extern "C" int64_t shared_gate(RadLaunchFn quant, RadLaunchFn gate, RadLaunchFn down,
    Scratch gate_need, Scratch down_need, RadStream stream, void **p, int m,
    void *work, int64_t bytes) {
    if (m < 1 || m > 64 || !quant || !gate || !down || !gate_need || !down_need || !p)
        return -1;
    for (int i = 0; i < 10; ++i) if (!p[i]) return -2;
    RadTensor q[] = {plane(p[0], RAD_BF16, m, 2048), plane(p[1], RAD_I8, m, 2048),
                     plane(p[2], RAD_F32, m, 16)};
    RadTensor g[] = {q[1], q[2], plane(p[3], RAD_I8, 1024, 2048),
                     plane(p[4], RAD_BF16, 1024, 16), plane(p[5], RAD_I8, m, 512),
                     plane(p[6], RAD_F32, m, 4)};
    RadTensor d[] = {g[4], g[5], plane(p[7], RAD_I8, 2048, 512),
                     plane(p[8], RAD_BF16, 2048, 4), plane(p[9], RAD_BF16, m, 2048)};
    RadParam gp[] = {RAD_INT("M",m),RAD_INT("N",1024),RAD_INT("K",2048),RAD_INT("group",128)};
    RadParam dp[] = {RAD_INT("M",m),RAD_INT("N",2048),RAD_INT("K",512),RAD_INT("group",128)};
    RadArgs qa{q,3,gp,4,nullptr,0,nullptr,0,1,-1,0};
    RadArgs ga{g,6,gp,4,work,bytes,nullptr,0,1,-1,0};
    RadArgs da{d,5,dp,4,work,bytes,nullptr,0,1,-1,0};
    auto gn=gate_need(&ga), dn=down_need(&da);
    if (gn < 0 || dn < 0) return -3;
    auto need = gn > dn ? gn : dn;
    if (bytes == -1) return need;
    if (!work || bytes < need) return -4;
    if (quant(&qa,stream) != RAD_OK) return -5;
    if (gate(&ga,stream) != RAD_OK) return -6;
    return down(&da,stream);
}
