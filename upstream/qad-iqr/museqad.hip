#include "projection.inc"
template<int count,bool nv=false>
__global__ void multi(const bf* x,const uint8_t* w,const void* s,const void* t,float* y,int N,int K,int ld,int pitch){
 
 int lane=threadIdx.x%32,n=blockIdx.x*4+threadIdx.x/32;
 if(n>=N)return;
 float v[count]={};
 for(int k=lane*8;k<K;k+=256){
  unsigned z=*(const unsigned*)(w+((size_t)n*K+k)/2);
  int p=n*(K/(nv?16:256))+k/(nv?16:256);
  float scale,zero=0;
  if constexpr(nv){
   unsigned a=((const uint8_t*)s)[p];
   scale=e4m3(a);
  }else{scale=__half2float(((const __half*)s)[p]);zero=__half2float(((const __half*)t)[p]);}
  #pragma unroll
  for(int i=0;i<8;i++){
   int c=(z>>(4*i))&15;
   float val=nv?fp4(c):c+zero;
   float weight=(float)bf(nv?(val*scale)*(*(const float*)t):val*scale);
   #pragma unroll
   for(int m=0;m<count;m++)v[m]=fmaf((float)x[m*ld+k+i],weight,v[m]);
  }
 }
 #pragma unroll
 for(int m=0;m<count;m++){
  for(int j=16;j;j>>=1)v[m]+=__shfl_xor(v[m],j,32);
  if(!lane)y[m*pitch+n]=v[m];
 }
}

#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_plugin.h"
constexpr int K=6656, V=202048, tag=0x514144;
static int layout(const RadParam*,int,int op,const RadEncoding* e,const int* sel,const RadTensor* t,int n,RadLayout* l){
 if(op!=1)return RAD_E_UNSUPPORTED;
 if(!e||e->transform[0]||e->n_planes!=3||n!=3||!t||!sel||!l)return RAD_E_DTYPE;
 const bool nv=rad_enc_is(e,"muse_nv16");
 if(!nv&&!rad_enc_is(e,"muse_qad256"))return RAD_E_DTYPE;
 int64_t N=t[0].shape[0];
 if(N!=V&&N!=V/2)return RAD_E_SHAPE;
 for(int i=0;i<3;i++){
  auto &p=e->plane[i];
  const char* role=i==0?"codes":i==1?"scale":nv?"scale.1":"offset";
  const auto dt=i==0?RAD_U4:!nv?RAD_F16:i==1?RAD_F8E4M3:RAD_F32;
  const int cols=i==0?1:!nv?256:i==1?16:0;
  const bool scalar=nv&&i==2;
  if(sel[i]!=i||strncmp(p.role,role,RAD_ENC_STR)||p.dtype!=dt||p.kind!=RAD_PLANE_TILED||
     p.block[0]!=(scalar?0:1)||p.block[1]!=cols||t[i].rank!=2||t[i].dtype!=p.dtype||
     t[i].shape[0]!=(scalar?1:N)||t[i].shape[1]!=(scalar?1:K/cols))return RAD_E_DTYPE;
 }
 *l={};l->tag=nv?"muse.nv16":"muse.qad256";l->dtype=tag+nv;l->rank=2;l->shape[0]=N;l->shape[1]=K;l->align=256;l->bytes=nv?N*3744+4:N*3432;
 return RAD_OK;
}
static int moveplanes(const RadParam*p,int np,int op,const RadEncoding* e,const int* sel,const RadTensor*t,int n,void* dst,int64_t bytes){
 RadLayout l{};int rc=layout(p,np,op,e,sel,t,n,&l);if(rc)return rc;
 if(!dst||l.bytes!=bytes)return RAD_E_SHAPE;
 for(int i=0;i<3;i++){
  if(!t[i].data)return RAD_E_INVAL;
  size_t m=i==0?3328*l.shape[0]:l.dtype==tag?52*l.shape[0]:i==1?416*l.shape[0]:4;memcpy(dst,t[i].data,m);dst=(char*)dst+m;
 }
 return RAD_OK;
}
__global__ void lookup(const int* ids,const unsigned char* w,const __half* s,const __half* z,bf* dst,int N,int off,int pitch){
 int m=blockIdx.x,g=blockIdx.y,k=g*256+threadIdx.x*2;
 unsigned row=(unsigned)ids[m]-off;
 float a=0,b=0;
 if(row<N){
  int i=row*26+g;
  float scale=__half2float(s[i]),zero=__half2float(z[i]);
  int q=w[row*3328+k/2];a=((q&15)+zero)*scale;b=((q>>4)+zero)*scale;
 }
 dst[(size_t)m*pitch+k]=bf(a);dst[(size_t)m*pitch+k+1]=bf(b);
}
__global__ void lookup_nv(const int* ids,const uint8_t* w,const uint8_t* s,const float* t,bf* dst,int N,int off,int pitch){
 int m=blockIdx.x,k=blockIdx.y*256+threadIdx.x*2;
 unsigned row=(unsigned)ids[m]-off;
 float a=0,b=0;
 if(row<N){
  float sc=e4m3(s[row*416+k/16]);
  int q=w[row*3328+k/2];
  a=(fp4(q&15)*sc)*(*t);b=(fp4(q>>4)*sc)*(*t);
 }
 dst[(size_t)m*pitch+k]=bf(a);dst[(size_t)m*pitch+k+1]=bf(b);
}
template<bool embed,bool nv> static int run(const RadArgs*a,RadStream stream){
 if(!a||a->n_t!=3)return RAD_E_INVAL;
 auto x=a->t[0],w=a->t[1],y=a->t[2];
 if(!x.data||!w.data||!y.data||w.dtype!=tag+nv||w.rank!=2||w.shape[1]!=K||x.dtype!=(embed?RAD_I32:RAD_BF16)||y.dtype!=(embed?RAD_BF16:RAD_F32))return RAD_E_DTYPE;
 int N=w.shape[0],off=0;
 if(N!=V&&N!=V/2)return RAD_E_SHAPE;
 for(int i=0;i<a->n_p;i++){
  auto p=a->p[i];
  if(!strcmp(p.key,"vocab_offset"))off=p.ival;
  if(!strcmp(p.key,"mult")&&p.dval!=1.)return RAD_E_UNSUPPORTED;
 }
 if(off<0||off+N>V||y.rank!=2||y.stride[1]!=1||y.stride[0]<(embed?K:N)||y.shape[1]!=(embed?K:N))return RAD_E_SHAPE;
 int M=embed?y.shape[0]:x.shape[0];
 if(M<=0||M>65536||M>y.shape[0])return RAD_E_SHAPE;
 auto wt=(const uint8_t*)w.data;const void* s=wt+3328*N;const void* z=wt+(nv?3744:3380)*N;
 hipStream_t st=(hipStream_t)stream;
 if(embed){
  if(x.rank!=1||x.stride[0]!=1||x.shape[0]<M)return RAD_E_STRIDE;
  if constexpr(nv)lookup_nv<<<dim3(M,26),128,0,st>>>((int*)x.data,wt,(const uint8_t*)s,(const float*)z,(bf*)y.data,N,off,y.stride[0]);
  else lookup<<<dim3(M,26),128,0,st>>>((int*)x.data,wt,(const __half*)s,(const __half*)z,(bf*)y.data,N,off,y.stride[0]);
 }else{
  if(x.rank!=2||x.shape[1]!=K||x.stride[1]!=1||x.stride[0]<K||x.stride[0]%8||((uintptr_t)x.data%16))return RAD_E_STRIDE;
  if(M==1)gemv<nv><<<(N+3)/4,128,0,st>>>((bf*)x.data,wt,s,z,(float*)y.data,N,K);
  else if(M==2)multi<2,nv><<<(N+3)/4,128,0,st>>>((bf*)x.data,wt,s,z,(float*)y.data,N,K,x.stride[0],y.stride[0]);
  else if(M==3)multi<3,nv><<<(N+3)/4,128,0,st>>>((bf*)x.data,wt,s,z,(float*)y.data,N,K,x.stride[0],y.stride[0]);
  else if(M==4)multi<4,nv><<<(N+3)/4,128,0,st>>>((bf*)x.data,wt,s,z,(float*)y.data,N,K,x.stride[0],y.stride[0]);
  else matrix<nv><<<dim3((N+63)/64,(M+63)/64),128,0,st>>>((bf*)x.data,wt,s,z,(float*)y.data,M,N,K,x.stride[0],y.stride[0]);
 }
 return hipGetLastError()==hipSuccess?RAD_OK:RAD_E_DEVICE;
}
template<bool embed> static int launch(const RadArgs*a,RadStream stream){
 if(!a||a->n_t!=3)return RAD_E_INVAL;
 return a->t[1].dtype==tag+1?run<embed,true>(a,stream):run<embed,false>(a,stream);
}
static RadKernelInfo row(bool emb){
 RadKernelInfo r{};r.name=emb?"muse_qad_lookup":"muse_qad_head";r.op=emb?"embed_lookup":"logits_gemm";r.family="vocab";r.computes="Muse trained grid";r.shape="K6656 V202048 TP1 or TP2";r.dtypes="U4 trained INT4 or NVFP4";r.domain=RAD_DOMAIN_DEVICE;r.priority=100;r.launch=emb?launch<true>:launch<false>;r.layout=layout;r.relayout=moveplanes;return r;
}
static const RadKernelInfo rows[]={row(true),row(false)};
static const RadPluginInfo info={RAD_PLUGIN_KERNEL,"museqad","0.2","isolated Muse QAD vocabulary","gfx1201"};
extern "C" uint32_t rad_plugin_abi_version(){return RAD_ABI_VERSION;}
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(){return &info;}
extern "C" int rad_kernel_count(){return 2;}
extern "C" const RadKernelInfo* rad_kernel_at(int i){return i>=0&&i<2?rows+i:nullptr;}
static const auto sub=rad_build_kernel_schema_subset(rows,2);
extern "C" int rad_kernel_schema_count(){return sub.count;}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i){return i>=0&&i<sub.count?sub.items[i]:nullptr;}
