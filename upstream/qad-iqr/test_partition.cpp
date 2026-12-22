#include "trellis_partition.h"
#include <cassert>
#include <algorithm>

int main() {
    using qad::Partition;
    using qad::Span;
    Span s{};
    Partition p(19968);
    assert(p.require(512) && p.require(128));
    assert(p.span(2,0,s) && s.first==0 && s.end==10240);
    assert(p.span(2,1,s) && s.first==10240 && s.end==19968);
    // Historical split at 9984 loses predecessor 9983 by wrapping at local row 0.
    assert(9984%512==256);
    for (int world : {1,2,3,4,8,39}) {
        int64_t next=0;
        for (int r=0;r<world;r++) {
            assert(p.span(world,r,s) && s.first==next && s.size()>0);
            assert(s.first%128==0 && s.end%128==0);
            for (int part : {0,1}) for (int i=0;i<s.size();i++) {
                const auto global=part*19968+s.first+i;
                const auto local=part*s.size()+i;
                for(int d=1;d<=5;d++) {
                    auto prev=[d](int64_t row){return row/512*512+(row+512-d)%512;};
                    assert(prev(global)==prev(local)+part*(19968-s.size())+s.first);
                }
            }
            next=s.end;
        }
        assert(next==19968);
    }
    assert(!p.span(40,0,s) && !p.span(0,0,s) && !p.span(2,-1,s) && !p.span(2,2,s));
    Partition mixed(2304);
    assert(mixed.require(384) && mixed.require(256));
    assert(mixed.span(2,0,s) && s.end==1536);
    assert(!mixed.require(0) && !mixed.span(1,0,s));
    Partition bad(9984);
    assert(!bad.require(512) && !bad.span(1,0,s));
    assert(!Partition(0).span(1,0,s));
    assert(!Partition(512).require(-128));
    Partition big(INT64_MAX);
    assert(big.require(INT64_MAX) && big.span(1,0,s) && s.size()==INT64_MAX);
}
