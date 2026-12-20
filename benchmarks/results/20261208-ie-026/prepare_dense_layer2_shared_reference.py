"""Materialize only the two private reference matrices for a one-factor causal diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource

import numpy as np

from audit_hc_up_sparse_consensus import checkpoint_bf16_words
from certify_dense_layer2_moe import dense, site_frames
from dense_layer2_shared_reference import CERT_SHA


def prepare(capture, checkpoint, certificate, dest):
    if not 0 < resource.getrlimit(resource.RLIMIT_AS)[0] <= 1024**3 or len(list(Path("/proc/self/task").iterdir())) != 1:
        raise ValueError("require one thread and at most 1 GiB address space")
    raw=certificate.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CERT_SHA:
        raise ValueError("wrong certificate")
    plan=json.loads(raw)
    if capture.name!=plan["capture"]:
        raise ValueError("wrong source capture")
    dest.mkdir(mode=0o700,exist_ok=False)
    with os.fdopen(os.open(dest/"certificate.json",os.O_WRONLY|os.O_EXCL|os.O_CREAT,0o600),"wb") as receipt:
        receipt.write(raw)
    for rank in (0,1):
        arm=plan["sites"]["shared-down_proj"][str(rank)]
        frames=site_frames(capture/"observations",rank,"shared-down_proj")
        weights=checkpoint_bf16_words(checkpoint,arm["key"],(2048,512))
        w=np.ascontiguousarray(weights[:,rank*256:(rank+1)*256])
        x=frames[0][0]
        if hashlib.sha256(x).hexdigest()!=arm["focal_inputs"][0] or hashlib.sha256(w).hexdigest()!=arm["weight"]:
            raise ValueError("incorrect live input or checkpoint shard")
        result,stats=dense(x,w)
        if (stats!=arm["solo"] or stats!=arm["mixed"] or result.shape!=(2164,2048)
                or result.dtype!=np.dtype("<u2") or not arm["matched_focal_operand"]):
            raise ValueError("recomputed exact reference differs")
        path=dest/f"shared-down-rank{rank}.raw"
        with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as out:
            out.write(memoryview(result).cast("B"))
        print(rank,stats["sha256"],path.stat().st_size)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","checkpoint","certificate","dest"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    prepare(a.capture,a.checkpoint,a.certificate,a.dest)
