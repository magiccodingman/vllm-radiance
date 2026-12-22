#include "r4d_plugin.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"

extern "C" int gen_rad_kv_store(const RadArgs*,RadStream);
static const RadConstraint store[]={
 C_EQ("head_dim",128),C_EQ("block_size",16),C_IN("kv_dtype","fp8_e4m3")};
static const RadConstraint read_kv[]={
 C_EQ("head_dim",128),C_EQ("block_size",16),C_IN("kv_dtype","fp8_e4m3"),
 C_IN("q_dtype","bf16"),C_EQ("gqa",6),C_EQ("window",0),C_EQ("causal",1)};
static const RadConstraint decode[]={
 C_EQ("head_dim",128),C_EQ("block_size",16),C_IN("kv_dtype","fp8_e4m3"),
 C_IN("q_dtype","bf16"),C_EQ("gqa",6),C_EQ("window",0),C_GE("causal",0),C_LE("q_len",10)};
static RadKernelInfo entry(int i) {
 RadKernelInfo r{};
 r.name=i==0?"nbkv_store":i==1?"nbkv_prefill":"nbkv_decode";
 r.op=i==0?"kv_store":"attn_paged";r.family="attn";r.computes="E4M3 cache with unit scales";
 r.shape="h128 bs16";r.dtypes="bf16 and fp8_e4m3";r.domain=RAD_DOMAIN_DEVICE;r.priority=100+i;
 r.constraints=i==0?store:i==1?read_kv:decode;r.n_constraints=i==0?3:i==1?7:8;
 r.launch=i==0?gen_rad_kv_store:i==1?r4d_rad_attn_prefill_h128_gqa6_i8:r4d_rad_attn_decode_h128_gqa6_i8;
 if(i==2)r.scratch=r4d_rad_attn_decode_h128_gqa6_i8_scratch;
 return r;
}
static const RadKernelInfo rows[]={entry(0),entry(1),entry(2)};
static const RadPluginInfo info={RAD_PLUGIN_KERNEL,"nbkv","0.1","Nanbeige E4M3 KV","gfx1201"};
extern "C" uint32_t rad_plugin_abi_version(){return RAD_ABI_VERSION;}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(){return &info;}
extern "C" int rad_kernel_count(){return 3;}
extern "C" const RadKernelInfo* rad_kernel_at(int i){return i>=0&&i<3?rows+i:nullptr;}
static const auto sub=rad_build_kernel_schema_subset(rows,3);
extern "C" int rad_kernel_schema_count(){return sub.count;}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i){return i>=0&&i<sub.count?sub.items[i]:nullptr;}
// This private plugin does not participate in the standalone dispatch recorder.
const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;
#include "r4d_args.h"
// Retain the default split law with no tuning override.
extern "C" void r4d_cfg_split(const RadArgs*, R4dSplitCfg* out){out->splits=0;}
