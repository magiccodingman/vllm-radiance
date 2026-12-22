// Experimental batch-one GEMV. One wave handles one output. No persistent expansion.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
using bf=__hip_bfloat16;
// Positive finite E4M3FN only. The converter checks all scale bytes.
__device__ float e4m3(unsigned a){
 return a<8?a*0.001953125f:__uint_as_float(((a>>3)+120)<<23 | ((a&7)<<20));
}
__device__ float fp4(int a){
  int z=a&7;
  float v=z<5?0.5f*z:z==5?3.f:z==6?4.f:6.f;
  return a&8?-v:v;
}
template<bool nv>
__global__ void gemv(const bf* x,const uint8_t* w,const void* s,const void* t,float* y,int N,int K){
 int lane=threadIdx.x%32,n=blockIdx.x*4+threadIdx.x/32;
 if(n>=N)return;
 float v=0;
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
   v=fmaf((float)x[k+i],(float)bf(nv?(val*scale)*(*(const float*)t):val*scale),v);
  }
 }
 for(int j=16;j;j>>=1)v+=__shfl_xor(v,j,32);
 if(!lane)y[n]=v;
}
using F8=float __attribute__((ext_vector_type(8)));
using B8=__bf16 __attribute__((ext_vector_type(8)));
template<bool nv> __global__ void matrix(const bf* x,const uint8_t* w,const void* s,const void* t,float* y,int M,int N,int K,int ld,int pitch){
 const int lane=threadIdx.x%32, sub=lane%16, halfk=8*(lane/16);
 const int n0=blockIdx.x*64+(threadIdx.x/32)*16,n=n0+sub,m0=blockIdx.y*64+sub;
 if(n0>=N)return;
 F8 acc[4]={};
 for(int l=0;l<K;l+=16){
  int k=l+halfk,p=n*(K/(nv?16:256))+k/(nv?16:256);
  unsigned z=*(const unsigned*)(w+((size_t)n*K+k)/2);
  float sc,zero=0;
  if constexpr(nv){
   unsigned a=((const uint8_t*)s)[p];
   sc=e4m3(a);
  }else{sc=__half2float(((const __half*)s)[p]);zero=__half2float(((const __half*)t)[p]);}
  B8 b;
  #pragma unroll
  for(int i=0;i<8;i++){
   int q=(z>>(4*i))&15;
   b[i]=(__bf16)(nv?(fp4(q)*sc)*(*(const float*)t):(q+zero)*sc);
  }
  #pragma unroll
  for(int i=0;i<4;i++){
   int m=m0+16*i;
   B8 a=*(const B8*)(x+(size_t)(m<M?m:0)*ld+k);
   acc[i]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b,a,acc[i]);
  }
 }
 #pragma unroll
 for(int i=0;i<4;i++)if(m0+16*i<M){
  #pragma unroll
  for(int e=0;e<8;e++)y[(size_t)(m0+16*i)*pitch+n0+halfk+e]=acc[i][e];
 }
}
