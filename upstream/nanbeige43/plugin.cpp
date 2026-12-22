#include "r4d_plugin.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"
static const RadConstraint limit[]={C_IN("dtype","fp8a8f32"),C_EQ("group",128),C_DIV("K",128),C_DIV("N",128),C_LE("M",64)};
static RadKernelInfo entry(bool small) {
 RadKernelInfo r{};
 r.name=small?"nbscale_decode":"nbscale_prefill";
 r.op="gemm_nt_q";r.family="gemm";r.computes="E4M3 WMMA with native F32 block scales";
 r.shape="K,N multiples of 128";r.dtypes="fp8a8f32";r.domain=RAD_DOMAIN_DEVICE;r.priority=small?101:100;
 r.constraints=limit;r.n_constraints=small?5:4;
 r.launch=small?r4d_rad_gemm_fp8a8_m16:r4d_rad_gemm_fp8a8_tiled;
 if(small)r.scratch=r4d_rad_gemm_fp8a8_m16_scratch;
 r.layout=r4d_rad_layout_fp8_block;r.relayout=r4d_rad_relayout_fp8_block;r.unrelayout=r4d_rad_unrelayout_fp8_block;
 return r;
}
static const RadKernelInfo rows[]={entry(true),entry(false)};
static const RadPluginInfo info={RAD_PLUGIN_KERNEL,"nbscale","0.1","Nanbeige FP32 scales","gfx1201"};
extern "C" uint32_t rad_plugin_abi_version(){return RAD_ABI_VERSION;}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(){return &info;}
extern "C" int rad_kernel_count(){return 2;}
extern "C" const RadKernelInfo* rad_kernel_at(int i){return i>=0&&i<2?rows+i:nullptr;}
static const auto sub=rad_build_kernel_schema_subset(rows,2);
extern "C" int rad_kernel_schema_count(){return sub.count;}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i){return i>=0&&i<sub.count?sub.items[i]:nullptr;}
// This private plugin does not participate in the standalone dispatch recorder.
const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;
