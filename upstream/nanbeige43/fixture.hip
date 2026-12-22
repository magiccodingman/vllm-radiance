// A single nonzero activation selects one scale block. FP32 and BF16-rounded
// scales must predict different words on at least one output per shape.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <bit>
#include <vector>
#include <cassert>
extern "C" long r4d_gemm_fp8a8_nt_m16_scratch(int,int,int);
extern "C" int r4d_gemm_fp8a8_nt_m16(long,long,long,long,long,int,int,int,int,int,int,int,long,long,long);
extern "C" int r4d_gemm_fp8a8_tiled(long,long,long,long,long,int,int,int,int,int,int,int,long);
unsigned bf(float x) {
    unsigned u=std::bit_cast<unsigned>(x);
    return (u+32767+((u>>16)&1))>>16;
}
template<class T> long upload(const std::vector<T>& v){
    void *p=nullptr;
    assert(hipMalloc(&p,sizeof(T)*v.size())==hipSuccess);
    assert(hipMemcpy(p,v.data(),sizeof(T)*v.size(),hipMemcpyHostToDevice)==hipSuccess);
    return (long)p;
}
int main(){
    constexpr int K=3072,N=256,G=K/128;
    for(int M : {1,8,64,128,257}){
        std::vector<unsigned char> a(M*K),w(N*K,0x38);
        std::vector<float> sa(M*G,1),sw(2*G);
        std::vector<unsigned short> y(M*N);
        for(int i=0;i<M;i++) a[i*K+(i%G)*128]=0x44; // E4M3 3
        for(int i=0;i<2*G;i++) sw[i]=1.003f+i*.026f;
        long x=upload(a),s=upload(sa),b=upload(w),t=upload(sw),z=upload(y);
        long bytes=M<=64?r4d_gemm_fp8a8_nt_m16_scratch(M,K,N):0;
        long temp=bytes?upload(std::vector<unsigned char>(bytes)):0;
        int rc=M<=64?r4d_gemm_fp8a8_nt_m16(x,s,b,t,z,M,K,N,K,G,K,G,temp,bytes,0)
                     :r4d_gemm_fp8a8_tiled(x,s,b,t,z,M,K,N,K,G,K,G,0);
        assert(rc==0 && hipMemcpy(y.data(),(void*)z,2*y.size(),hipMemcpyDeviceToHost)==hipSuccess);
        int changed=0;
        for(int i=0;i<M*N;i++){
            float scale=sw[(i%N)/128*G+(i/N)%G];
            changed+=bf(3*scale)!=bf(3*std::bit_cast<float>(bf(scale)<<16));
            assert(y[i]==bf(3*scale));
        }
        assert(changed>0);
        printf("M=%d exact=%d distinguishes_rounded_scale=%d\n",M,M*N,changed);
        for(long p:{x,s,b,t,z,temp}) if(p) assert(hipFree((void*)p)==hipSuccess);
    }
}
