"""Bound the established direct-rounding projector on authentic wide operands."""
import json
from pathlib import Path
import sys

import torch

from bf16_partials_device import fused_partition_center
from qsa_exact_operation_panel import build_partitioned_exact_projection
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import PACKED, checkpoint_qkv, differing
from screen_mhm_projection_family import load_attention, load_gdn, timed
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl


def screen(frames, weight):
    a,b=frames.values()
    if a[2]!=b[2] or a[3]!=b[3]:
        raise ValueError("different owned row geometry or weight layout")
    offsets=a[2]
    differing_rows=[i for i,(x,y) in enumerate(zip(a[1],b[1],strict=True)) if differing(x,y)]
    panel=sorted(set(differing_rows)|{0,len(offsets)-1})
    chosen=[offsets[i] for i in panel]
    focal={m:frame[0][PACKED[m]:PACKED[m]+1424] for m,frame in frames.items()}
    if differing(*focal.values()):
        raise ValueError("focal inputs are not identical in both placements")
    oracle,_=certify_tiled_fp64_bf16_projection(focal[2718][chosen],weight)
    gpu_weight=torch.empty_strided(weight.shape,tuple(a[3]),dtype=weight.dtype,device="cuda")
    gpu_weight.copy_(weight)
    report={}
    projections={m:[] for m in PACKED}
    row_tiles=[]
    for m,(activation,stock,offsets,_) in frames.items():
        packed=activation.cuda()
        gpu=focal[m].cuda()
        frozen=rocm_unquantized_gemm_impl(packed,gpu_weight,None)[[PACKED[m]+i for i in offsets]].cpu()
        if differing(frozen,stock):
            raise ValueError("native stock no longer reproduces the observed projection")
        report[m]={"stock_packed_ms":timed(lambda:rocm_unquantized_gemm_impl(packed,gpu_weight,None),5),
                   "stock_owned_ms":timed(lambda:rocm_unquantized_gemm_impl(gpu,gpu_weight,None),5),
                   "exact_owned_tile_ms":[]}
    for start in range(0,len(gpu_weight),2048):
        stop=min(start+2048,len(gpu_weight))
        reference,_,tile_rows=build_partitioned_exact_projection(
            gpu_weight[start:stop].contiguous(),fused_center=fused_partition_center)
        row_tiles.append(tile_rows)
        for m in PACKED:
            gpu=focal[m].cuda()
            result=reference(gpu).cpu()
            misses=differing(result[chosen],oracle[:,start:stop].contiguous())
            if misses:
                raise ValueError(f"exact candidate differs on channels {start}:{stop} by {misses}")
            reverse=reference(gpu.flip(0).contiguous()).flip(0).cpu()
            if differing(result,reverse):
                raise ValueError("exact candidate differs under owned row reversal")
            projections[m].append(result)
            report[m]["exact_owned_tile_ms"].append(timed(lambda:reference(gpu),3))
        del reference, _
    if any(differing(a,b) for a,b in zip(*projections.values(),strict=True)):
        raise ValueError("exact candidate outputs differ between placement receipts")
    for row in report.values():
        row["exact_owned_sum_tile_ms"]=sum(row["exact_owned_tile_ms"])
    return {"tile_rows":row_tiles,"output_tile_max_channels":2048,"owned_rows":1424,
            "reference_words":oracle.numel(),"cells":report}


def main():
    checkpoint,gdn,qkv=map(Path,sys.argv[1:])
    torch.set_num_threads(4)
    output={}
    for rank in (0,1):
        torch.cuda.set_device(rank)
        weight=checkpoint_weight(checkpoint,rank,4)
        qweight=checkpoint_qkv(checkpoint,rank)
        output[rank]={"gdn_qkvz":screen(load_gdn(gdn,rank,weight),weight),
                      "main_qkv":screen(load_attention(qkv,rank,qweight),qweight)}
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
