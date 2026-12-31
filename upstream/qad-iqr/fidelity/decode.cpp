#include "lq_grid.h"
#include <cstring>
static_assert(sizeof(RadEncoding)==568);
extern "C" int decoded(const void* enc,long r,long c,const void*const* planes,long start,long n,float*out){
 RadEncoding e;
 memcpy(&e,enc,sizeof(e));
 if (strcmp(e.transform,"fwht128") || (e.n_planes!=4 && e.n_planes!=5)) return -1;
 return lq::grid_tcq_decode(&e,r,c,planes,start,n,out);
}
