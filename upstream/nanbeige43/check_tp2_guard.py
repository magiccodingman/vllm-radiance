"""Compile the Nanbeige admission predicate directly from the optional source patch."""

import subprocess
import tempfile
from pathlib import Path


def verify():
    code = Path(__file__).with_name("iq8r-lora.patch").read_text()
    lines = [
        line[1:]
        for line in code.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    predicate = "\n".join(lines).split("    if ((!gen_scope", 1)[0]
    src = (
        r"""
#include <cstring>
#include <string>
#include <vector>
#include <cassert>
enum { RAD_SHARD_NONE, RAD_SHARD_ROW, RAD_I8 };
struct {
    struct {int rank = 0, world_size = 2;} ctx;
    struct {const char *arch_id = "nanbeige"; int n_layers = 22;} meta;
} prog;
struct {
    struct {const char* dtype="i8a8h"; const char* get_s(const char*) {return dtype;}} base;
} op;
struct Weight {
    std::string name = "blk.0.attn_qkv.weight";
    struct {
        int rank=2, shard=RAD_SHARD_ROW, shape[2]={4096,3072}, n_row_parts=3;
        int row_parts[3]={3072,512,512};
    } decl;
    bool enc_known=true;
    struct {int n_planes=1; struct {int dtype=RAD_I8;} plane[1];} enc;
    std::vector<int> row_order;
    int shard_hi=0,n_part_spans=0,part_total[3]={6144,1024,1024};
    int part_lo[3]={},part_hi[3]={3072,512,512};
};
bool accepts(const Weight& w) {
"""
        + predicate
        + r"""
    return nanbeige;
}
int main() {
    Weight w;
    for(int r : {0,1}) {
        prog.ctx.rank=r;
        assert(accepts(w));
        Weight s=w;
        s.n_part_spans=3;
        for(int i=0;i<3;i++) {
            s.part_lo[i]=r*s.decl.row_parts[i];
            s.part_hi[i]+=s.part_lo[i];
        }
        assert(accepts(s));
        ++s.part_lo[2];
        assert(!accepts(s));
    }
    prog.ctx.rank=2; assert(!accepts(w));
    prog.ctx.rank=0;
    auto bad=w; bad.decl.shard=RAD_SHARD_NONE; assert(!accepts(bad));
    bad=w; bad.decl.row_parts[1]--; bad.decl.row_parts[2]++; assert(!accepts(bad));
    bad=w; bad.row_order={1,0}; assert(!accepts(bad));
    bad=w; bad.decl.shape[1]=1536; assert(!accepts(bad));
    bad=w; bad.enc_known=false; assert(!accepts(bad));
    bad=w; bad.name="blk.2.ffn_gate.weight"; assert(!accepts(bad));
    prog.ctx.world_size=4; assert(!accepts(w));
    prog.ctx.world_size=1; assert(!accepts(w));
    w.decl.shape[0]=8192; assert(accepts(w));
    prog.ctx.world_size=2; assert(!accepts(w));
}
"""
    )
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "guard"
        subprocess.run(
            ["c++", "-std=c++20", "-x", "c++", "-", "-o", exe],
            input=src,
            text=True,
            check=True,
        )
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    verify()
