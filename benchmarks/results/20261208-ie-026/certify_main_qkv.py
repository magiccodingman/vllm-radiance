"""Make a private canonical fixture from authenticated native main QKV captures."""
import json
from pathlib import Path
import sys

import torch

from replay_qsa3_qkv import PACKED, checkpoint_qkv, digest, differing, load_frame
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection


def select(checkpoint, capture, rank):
    weight = checkpoint_qkv(checkpoint, rank)
    records = [[json.loads(line) for line in (capture / f"{site}-rank{rank}.jsonl").read_text().splitlines()]
               for site in ("producer-spans", "qsa3-attention")]
    frames = {m: load_frame(capture,rank,m,rows,weight)[0]
              for m,rows in zip(PACKED,zip(*records,strict=True),strict=True)}
    a,b = frames.values()
    offsets = list(a["offsets"])
    if offsets != list(b["offsets"]):
        raise ValueError("mismatched reference rows")
    different = {i for i,(left,right) in enumerate(zip(a["result"],b["result"],strict=True))
                 if differing(left,right)}
    return weight, frames, offsets, different


def main():
    checkpoint,capture,fixture,summary=map(Path,sys.argv[1:])
    torch.set_num_threads(4)
    data=[select(checkpoint,capture,rank) for rank in (0,1)]
    if data[0][2] != data[1][2]:
        raise ValueError("reference offset list differs by rank")
    selected=sorted(data[0][3] | data[1][3])
    result={}
    manifest={}
    for rank,(weight,frames,offsets,different) in enumerate(data):
        picked=[offsets[i] for i in selected]
        inputs=[frame["activation"][[PACKED[m]+i for i in picked]] for m,frame in frames.items()]
        if differing(*inputs):
            raise ValueError("selected rank-local QKV inputs differ")
        oracle,receipt=certify_tiled_fp64_bf16_projection(inputs[0],weight)
        result[rank]=dict(offsets=picked,input=inputs[0],weight_sha256=digest(weight),
                          stock={m:frame["result"][selected] for m,frame in frames.items()},canonical=oracle)
        manifest[rank]=dict(offsets=picked,rank_affected_rows=len(different),reference_sha256=digest(oracle),
                            elements=oracle.numel(),weight_sha256=digest(weight))
    with fixture.open("xb") as stream:
        torch.save(result,stream)
    summary.write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
