#include "museqad.hip"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#define OK(e) do {if ((e)!=hipSuccess) abort();}while(0)
template<bool nv> int test(){
 constexpr int V=202048,K=6656;
 uint8_t *w; __half *s,*z; bf *x,*b; float *a,*d;int *ids;
 OK(hipMallocManaged(&w,V*3328));OK(hipMallocManaged(&s,V*416));OK(hipMallocManaged(&z,V*52));
 OK(hipMallocManaged(&x,4*(K+8)*2));OK(hipMallocManaged(&a,4*V*4));OK(hipMallocManaged(&d,4*(V+4)*4));
 OK(hipMallocManaged(&ids,32));OK(hipMallocManaged(&b,8*(K+8)*2));
 int keys[]={0,1,101022,101023,101024,101025,V-2,V-1};
 memcpy(ids,keys,32);
 for(int i=0;i<4*(K+8);i++)x[i]=bf(float((i*73%197)-98)/19);
 for(int tp:{1,2})for(int r=0;r<tp;r++)for(int emb:{0,1}){
  int N=V/tp,off=N*r;
  char path[120];snprintf(path,sizeof path,"/out/%s/%s.weight.bin",nv?"vocab":"int4-vocab",emb?"token_embd":"output");
  FILE*f=fopen(path,"rb");if(!f)return 2;
  auto read=[&](void*p,int at,int n){if(fseek(f,at+n*off,SEEK_SET)||fread(p,n,N,f)!=N)abort();};
  read(w,0,3328);if(nv){
   read(s,V*3328,416);
   if(fseek(f,V*3744,SEEK_SET)||fread(z,4,1,f)!=1)abort();
  }else{read(s,V*3328,52);read(z,V*3380,52);}fclose(f);
  if(emb){
   if constexpr(nv)lookup_nv<<<dim3(8,26),128>>>(ids,w,(const uint8_t*)s,(const float*)z,b,N,off,K+8);
   else lookup<<<dim3(8,26),128>>>(ids,w,s,z,b,N,off,K+8);OK(hipDeviceSynchronize());
   for(int i=0;i<8;i++)for(int j=0;j<K;j++){
    int t=keys[i]-off,u=t*26+j/256;
    float expected=0;
    if(t>=0&&t<N&&nv){
     const float table[]={0,.5,1,1.5,2,3,4,6};
     int c=(w[t*3328+j/2]>>(4*(j%2)))&15;
     int h=((unsigned char*)s)[t*416+j/16];
     float scale=h<8?h/512.f:ldexpf(1+(h%8)/8.f,h/8-7);
     expected=(float)bf((c>=8?-1:1)*table[c%8]*scale*(*(float*)z));
    }else if(t>=0&&t<N)expected=(float)bf((((w[t*3328+j/2]>>(4*(j%2)))&15)+float(z[u]))*float(s[u]));
    if(expected!=float(b[i*(K+8)+j]))return 3;
   }
   printf("TP%d rank%d lookup exact %d\n",tp,r,8*K);
  }else{
   for(int i=0;i<4;i++)gemv<nv><<<N/4,128>>>(x+i*(K+8),w,s,z,a+i*N,N,K);
   OK(hipDeviceSynchronize());
#define LAUNCH(m) multi<m,nv><<<N/4,128>>>(x,w,s,z,d,N,K,K+8,N+4)
   for(int m=2;m<=4;m++){
    if(m==2){LAUNCH(2);}else if(m==3){LAUNCH(3);}else{LAUNCH(4);}
    OK(hipDeviceSynchronize());
    for(int i=0;i<m;i++)if(memcmp(d+i*(N+4),a+i*N,N*4))return 4;
    printf("TP%d rank%d M%d byte exact %d\n",tp,r,m,N*m);
   }
  }
 }

 for(void*p:std::vector<void*>{w,s,z,x,a,d,ids,b})OK(hipFree(p));
 return 0;
}
int main(){
 puts("NVFP4");int rc=test<true>();if(rc)return rc;
 puts("INT4");return test<false>();
}
