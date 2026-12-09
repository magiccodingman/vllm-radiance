"""Matched operation-only MHM screen against authenticated QKVZ and main QKV."""
import json
from pathlib import Path
from statistics import median
import sys

import torch

from bf16_dual_wmma_prefill import launch
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import PACKED, checkpoint_qkv, digest, differing, load_frame
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_gdn(root, rank, weight):
    frames={}
    for row in read_lines(root/f"qkvz-layer4-rank{rank}.jsonl"):
        m=row["packed"]
        if m not in PACKED or row["rank"]!=rank or row["weight_sha256"]!=digest(weight):
            raise ValueError("GDN projection shard or geometry differs")
        source=torch.load(root/f"qkvz-private-rank{rank}-m{m}.pt",map_location="cpu",weights_only=True)
        packed,stock=source["packed_input"],source["focal_stock"]
        if packed.shape!=(m,2048) or stock.shape!=(1424,6144) or digest(packed[PACKED[m]:])!=row["logical_input_sha256"]:
            raise ValueError("GDN packed input and stock output were not authenticated")
        if any([digest(x) for x in stock[:,a:b]]!=row["parts"][piece] for piece,a,b in (("qkv",0,4096),("z",4096,6144))):
            raise ValueError("GDN stock output fingerprint changed")
        frames[m]=(packed,stock,list(range(1424)),row["descriptor"]["weight_stride"])
    return frames


def load_attention(root, rank, weight):
    spans=read_lines(root/f"producer-spans-rank{rank}.jsonl")
    trace=read_lines(root/f"qsa3-attention-rank{rank}.jsonl")
    frames={}
    for m,pair in zip(PACKED,zip(spans,trace,strict=True),strict=True):
        frame,meta=load_frame(root,rank,m,pair,weight)
        frames[m]=(frame["activation"],frame["result"],frame["offsets"],meta["strides"])
    return frames


def timed(fn, repetitions=9):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    intervals=[]
    for _ in range(repetitions):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        what=fn()
        end.record()
        end.synchronize()
        intervals.append(begin.elapsed_time(end))
        del what
    return median(intervals)


def screen(frames, weight):
    m0,m1=PACKED
    a,b=frames[m0],frames[m1]
    if a[2]!=b[2] or a[3]!=b[3]:
        raise ValueError("packed control panel differs")
    offsets=a[2]
    affected=[i for i,(x,y) in enumerate(zip(a[1],b[1],strict=True)) if differing(x,y)]
    same=[i for i in range(len(offsets)) if i not in affected]
    panel=sorted(set(affected)|set(same[::max(1,len(same)//6)][:6]))
    if not 0<len(panel)<=128:
        raise ValueError("reference panel exceeds bounded CPU oracle shape")
    common=[frames[m][0][[PACKED[m]+offsets[i] for i in panel]] for m in PACKED]
    if differing(*common):
        raise ValueError("independent reference inputs differ across placements")
    reference,_=certify_tiled_fp64_bf16_projection(common[0],weight)
    gpu_weight=torch.empty_strided(weight.shape,tuple(a[3]),device="cuda",dtype=weight.dtype)
    gpu_weight.copy_(weight)
    if not gpu_weight.is_contiguous():
        raise ValueError("MHM projector requires the checked contiguous weight layout")
    outputs={}
    stats={}
    for m,(activation,stock,offsets,_) in frames.items():
        data=activation.cuda()
        positions=[PACKED[m]+i for i in offsets]
        native=rocm_unquantized_gemm_impl(data,gpu_weight,None)[positions].cpu()
        if differing(native,stock):
            raise ValueError("original native operation failed frozen output replay")
        row={"stock_ms":timed(lambda:rocm_unquantized_gemm_impl(data,gpu_weight,None)),
             "stock_reference_different_words":differing(stock[panel],reference),"modes":{}}
        for mode in ("dual","group2"):
            out=torch.empty((m,len(gpu_weight)),device="cuda",dtype=torch.bfloat16)
            def run():
                launch(mode,data,gpu_weight,out,64)
            run()
            values=out[positions].cpu()
            outputs[(m,mode)]=values
            row["modes"][mode]={"preallocated_operation_ms":timed(run),
                                "reference_different_words":differing(values[panel],reference),
                                "native_different_words":differing(values,stock)}
        stats[m]=row
    return {"reference_rows":len(panel),"reference_words":reference.numel(),"focal_rows":len(offsets),
            "stock_placement_different_words":differing(a[1],b[1]),
            "candidate_placement_different_words":{mode:differing(outputs[m0,mode],outputs[m1,mode])
                                                  for mode in ("dual","group2")},
            "cells":stats}


def main():
    checkpoint,gdn,qkv=map(Path,sys.argv[1:])
    torch.set_num_threads(4)
    output={}
    for rank in (0,1):
        torch.cuda.set_device(rank)
        if torch.cuda.get_device_properties(rank).gcnArchName.split(":")[0]!="gfx1201":
            raise ValueError("unexpected experimental device")
        gdn_weight=checkpoint_weight(checkpoint,rank,4)
        qkv_weight=checkpoint_qkv(checkpoint,rank)
        output[rank]={"gdn_qkvz":screen(load_gdn(gdn,rank,gdn_weight),gdn_weight),
                      "main_qkv":screen(load_attention(qkv,rank,qkv_weight),qkv_weight)}
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
