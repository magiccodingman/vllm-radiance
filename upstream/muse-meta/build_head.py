"""Produce a separate, opt-in plugin source from exact !118 inputs."""

import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
for name, digest in {
    "museqad.hip": "346f8376bd213514f0a66640c33f1d60c43a41ad78c2d479680c1b25b69040dd",
    "projection.inc": "fa3cfd2db0cdcdd0e97c51d155730137259dc53152542d246a493ba630e3da3b",
}.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)
src = (root / "museqad.hip").read_text()
anchor = "  else matrix<nv>"
if src.count(anchor) != 1:
    raise ValueError(anchor)
calls = []
for count in (1, 2, 4):
    size = 16 * count
    cond = f" && M<={size}" if count < 4 else ""
    calls.append(
        f"  else if(!nv{cond})qad_grouped<{count}><<<dim3((N+63)/64,(M+{size - 1})/{size}),128,0,st>>>"
        "((bf*)x.data,wt,s,z,(float*)y.data,M,N,K,x.stride[0],y.stride[0]);"
    )
with (root / "grouped.hip").open("x") as out:
    out.write(
        src.replace(anchor, "\n".join([*calls, anchor])).replace(
            '#include "projection.inc"',
            '#include "projection.inc"\n#include "efficient_head.hip"',
        )
    )
