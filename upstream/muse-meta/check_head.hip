// Build with the pinned !118 projection.inc. Synthetic data, real rank geometry.
#include "projection.inc"
#include "efficient_head.hip"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CHECK(x) do {if ((x)!=hipSuccess) std::abort();} while(0)
int main(){
    constexpr int N=101024,K=6656,L=256;
    bf *x; uint8_t *w; __half *s,*t; float *y,*ref;
    CHECK(hipMalloc(&x,L*K*2));CHECK(hipMalloc(&w,N*K/2));
    CHECK(hipMalloc(&s,N*K/128));CHECK(hipMalloc(&t,N*K/128));
    CHECK(hipMalloc(&y,L*N*4));CHECK(hipMalloc(&ref,L*N*4));
    std::vector<unsigned char> bytes(N*K/2);
    unsigned h=19937;
    for(auto &v:bytes){h=h*1664525+1013904223;v=h>>24;}
    CHECK(hipMemcpy(w,bytes.data(),bytes.size(),hipMemcpyHostToDevice));
    std::vector<bf> a(L*K);
    for(int i=0;i<L*K;i++)a[i]=bf((bytes[i]-128)*.0071f);
    CHECK(hipMemcpy(x,a.data(),a.size()*2,hipMemcpyHostToDevice));
    std::vector<__half> scales(N*K/256);
    for(int i=0;i<scales.size();i++)scales[i]=__float2half((bytes[i]+1)*.000091f);
    CHECK(hipMemcpy(s,scales.data(),scales.size()*2,hipMemcpyHostToDevice));
    for(int i=0;i<scales.size();i++)scales[i]=__float2half(-7.83f+bytes[i]*.0062f);
    CHECK(hipMemcpy(t,scales.data(),scales.size()*2,hipMemcpyHostToDevice));
    hipEvent_t start,end;CHECK(hipEventCreate(&start));CHECK(hipEventCreate(&end));
    for(int m:{5,8,16,32,64,65,128,256}){
        auto launch=[&](int kind){
            dim3 grid((N+63)/64,(m+63)/64);
            if(kind==0)matrix<false><<<grid,128>>>(x,w,s,t,ref,m,N,K,K,N);
            else if(kind==1)qad_grouped<1><<<dim3(grid.x,(m+15)/16),128>>>(x,w,s,t,y,m,N,K,K,N);
            else if(kind==2)qad_grouped<2><<<dim3(grid.x,(m+31)/32),128>>>(x,w,s,t,y,m,N,K,K,N);
            else qad_grouped<4><<<grid,128>>>(x,w,s,t,y,m,N,K,K,N);
        };
        std::vector<unsigned> base(m*N),trial(m*N);
        launch(0);
        CHECK(hipMemcpy(base.data(),ref,m*N*4,hipMemcpyDeviceToHost));
        for(int k=1;k<4;k++){
            CHECK(hipMemset(y,255,m*N*4));launch(k);
            CHECK(hipMemcpy(trial.data(),y,m*N*4,hipMemcpyDeviceToHost));
            if(trial!=base){fprintf(stderr,"Mismatch M%d variant%d\n",m,k);return 1;}
        }
        printf("%d",m);
        for(int k:{0,1,2,3,0}){
            std::vector<float> ms;
            for(int it=0;it<7;it++){
                CHECK(hipEventRecord(start));for(int j=0;j<4;j++)launch(k);
                CHECK(hipEventRecord(end));CHECK(hipEventSynchronize(end));
                float elapsed;CHECK(hipEventElapsedTime(&elapsed,start,end));ms.push_back(elapsed/4);
            }
            std::sort(ms.begin(),ms.end());printf(" %.5f",ms[3]);
        }
        puts("");fflush(stdout);
    }
}
