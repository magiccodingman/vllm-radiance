"""Generate isolated research-only G32 stores for fresh KLD recordings, never serving."""

import sys
from pathlib import Path

trial = sys.argv[1]
assert trial in ("key97", "value97", "both97", "both94", "fit")
p = Path("live/src/libgeneric/gen_qkv_norm_rope.hip")
s = p.read_text()
i = s.index("        const __fp16 scale", s.index("if constexpr (KV == 4)"))
j = s.index("        int next", i)
# K metadata offset 128, V metadata 144 relative to row start + 64.
condition = {"key97": "soff-off == 128", "value97": "soff-off == 80"}.get(trial, "true")
factor = "0.94f" if trial == "both94" else "0.97f"
body = """
        __fp16 scale=0, offset=0;
        int q=0;
        float best=0;
        #pragma unroll
        for (int step=0; step<COUNT; ++step) {
            const float f=FACTOR;
            const __fp16 a=(__fp16)fmaxf(span*f/15.f,0x1p-24f);
            const float left=lo+(hi-lo)*(0.5f*(1.0f-f));
            const __fp16 b=(__fp16)(left/(float)a);
            int code=(int)fminf(15.f,fmaxf(0.f,rintf(x/(float)a-(float)b)));
            float e=x-(float)(_Float16)(((_Float16)code+(_Float16)b)*(_Float16)a);
            e*=e;
            #pragma unroll
            for (int shift=16; shift; shift>>=1) e+=__shfl_xor(e,shift,32);
            if (step==0 || e<best) { best=e; q=code; scale=a; offset=b; }
        }
"""
f = (
    "(step==0 ? 1.f : step==1 ? .97f : step==2 ? .94f : 1.02f)"
    if trial == "fit"
    else f"({condition} ? {factor} : 1.f)"
)
body = body.replace("COUNT", "4" if trial == "fit" else "1").replace("FACTOR", f)
out = Path("extra") / trial / p.name
out.parent.mkdir(exist_ok=True)
out.write_text(s[:i] + body + s[j:])
