#include "muse_policy.h"
#include <cassert>
int main() {
    rad::MusePolicy p;
    int64_t now = 1000;
    auto tick = [&](int n, int context, int emitted, int dt, uint64_t seq = 1) {
        now += dt;
        return p.choose({n,context,emitted,seq,true},now,true);
    };
    assert(tick(1,512,1,100)==16);
    assert(tick(1,49152,1,100)==8);
    assert(tick(4,256,4,100)==8);
    assert(tick(8,256,8,100)==4);
    assert(tick(32,256,32,100)==2);
    assert(tick(22,256,22,100)==2);
    assert(tick(22,256,22,100)==2);
    assert(tick(20,256,20,100)==4);
    assert(tick(4,256,4,100)==8);
    for (int i=0;i<15;++i) tick(1,256,2,18000);
    assert(p.rows==8 && p.probing);
    for (int i=0;i<14;++i) tick(1,256,2,20000);
    assert(p.rows==16 && p.decided);
    for (int i=0;i<15;++i) tick(1,256,2,18000,2);
    assert(p.rows==8 && p.probing);
    for (int i=0;i<14;++i) tick(1,256,2,13000,2);
    assert(p.rows==8 && p.decided);
    assert(tick(1,256,2,12000,3)==16);
}
