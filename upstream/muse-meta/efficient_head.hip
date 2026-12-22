// Opt-in INT4 head only. Keep the original BF16 rounding and WMMA K order.
// Each lane reads four successive 32-bit words. Each pair of lanes for a
// column consumes one aligned 32-byte segment over four WMMA instructions.
template<int rows>
__global__ void qad_grouped(const bf* x,const uint8_t* w,const void* s,const void* t,
                            float* y,int M,int N,int K,int ld,int pitch){
    const int lane=threadIdx.x%32, sub=lane%16, halfk=8*(lane/16);
    const int n0=blockIdx.x*64+(threadIdx.x/32)*16,n=n0+sub;
    const int m0=blockIdx.y*(16*rows)+sub;
    if(n0>=N)return;
    F8 acc[rows]={};
    for(int l=0;l<K;l+=64){
        const int p=n*(K/256)+l/256;
        float sc=__half2float(((const __half*)s)[p]);
        float zero=__half2float(((const __half*)t)[p]);
        using Words=unsigned __attribute__((ext_vector_type(4)));
        Words a4=*(const Words*)(w+((size_t)n*K+l)/2+(lane/16)*16);
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned low=__shfl(a4[(j%2)*2],sub+16*(j/2),32);
            unsigned high=__shfl(a4[(j%2)*2+1],sub+16*(j/2),32);
            unsigned z=lane<16?low:high;
            B8 b;
            #pragma unroll
            for(int i=0;i<8;i++){
                int q=(z>>(4*i))&15;
                b[i]=(__bf16)((q+zero)*sc);
            }
            #pragma unroll
            for(int i=0;i<rows;i++){
                int m=m0+16*i;
                B8 a=*(const B8*)(x+(size_t)(m<M?m:0)*ld+l+16*j+halfk);
                acc[i]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b,a,acc[i]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<rows;i++)if(m0+16*i<M){
        #pragma unroll
        for(int e=0;e<8;e++)y[(size_t)(m0+16*i)*pitch+n0+halfk+e]=acc[i][e];
    }
}
