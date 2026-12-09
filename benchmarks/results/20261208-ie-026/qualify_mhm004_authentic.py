"""Independently qualify MHM-004 against held IE-026 operands."""
import json
from pathlib import Path
import sys
import torch
from bf16_certified_digit_pipeline import Pipeline, controls, offset_clone, same_bits
from bf16_partials_device import fused_partition_center
from qsa_exact_operation_panel import build_partitioned_exact_projection
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import PACKED, checkpoint_qkv, differing
from screen_mhm_projection_family import load_attention, load_gdn, timed
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl


def reject_count(plan):
    return int((plan.output.view(torch.int16)==0x7FC0).sum())


def screen(frames, weight):
    w=weight.cuda().contiguous()
    force=[]
    changed_peer=None
    first=min(PACKED)
    for m,(activation,stock,offsets,stride) in frames.items():
        if tuple(w.stride())!=tuple(stride):
            raise ValueError("live stock weight layout differs")
        values=activation.cuda()
        focal=values[PACKED[m]:].contiguous()
        observed=rocm_unquantized_gemm_impl(values,w,None)[[PACKED[m]+i for i in offsets]].cpu()
        if differing(stock,observed):
            raise ValueError("frozen stock replay failed")
        force.append(focal)
        changed_peer=values[:1424].contiguous()
    if differing(*(r.cpu() for r in force)):
        raise ValueError("authenticated placements do not contain the same owned rows")
    rows=force[0]
    panel=sorted(set([0,107,240,875,1131,1393,len(rows)-1]))
    oracle,_=certify_tiled_fp64_bf16_projection(rows[panel].cpu(),weight)
    plan=Pipeline(rows.clone(),w,fallback_capacity=rows.shape[0]*w.shape[0]//8)
    plan.run()
    count=int(plan.count)
    if reject_count(plan) or count>plan.capacity:
        raise ValueError(f"authentic panel rejected: requested {count}, capacity {plan.capacity}")
    frozen=plan.output.clone()
    if differing(frozen[panel].cpu(),oracle):
        raise ValueError("independent CPU direct rounding mismatch")
    for start in range(0,len(w),2048):
        stop=min(start+2048,len(w))
        reference,_,_=build_partitioned_exact_projection(w[start:stop].contiguous(),fused_center=fused_partition_center)
        output=reference(rows)
        if not same_bits(output,frozen[:,start:stop]):
            raise ValueError(f"full owned-row exact oracle mismatch at channel {start}")
        del output,reference
    graph=torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=w.device)
    stream.wait_stream(torch.cuda.current_stream(w.device))
    with torch.cuda.stream(stream):
        plan.run()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        plan.run()
    plan.x.copy_(rows.flip(0))
    graph.replay()
    if reject_count(plan) or not same_bits(plan.output.flip(0),frozen):
        raise ValueError("full reversal mismatch")
    plan.x.copy_(changed_peer)
    plan.x[0].copy_(rows[0])
    graph.replay()
    if reject_count(plan) or not same_bits(plan.output[0],frozen[0]):
        raise ValueError("changed peer affects owned focal row")
    plan.x.copy_(rows)
    graph.replay()
    if reject_count(plan) or not same_bits(plan.output,frozen):
        raise ValueError("graph restore mismatch")
    offsets=Pipeline(offset_clone(rows[:8]),offset_clone(w),fallback_capacity=8*len(w)//8)
    offsets.run()
    if reject_count(offsets) or not same_bits(offsets.output,frozen[:8]):
        raise ValueError("offset or reduced geometry changed certified outputs")
    m1=[]
    for i in panel:
        a=Pipeline(rows[i:i+1],w)
        a.run()
        rejected=reject_count(a)
        b=Pipeline(rows[i:i+1],w,fallback_capacity=len(w)//8)
        b.run()
        if reject_count(b) or not same_bits(b.output,frozen[i:i+1]):
            raise ValueError(f"explicit M1 certificate rejection or mismatch at row {i}: {int(b.count)}")
        if rejected and int(a.count)<=a.capacity:
            raise ValueError("unexpected default M1 rejection")
        m1.append(dict(offset=i,default_requested=int(a.count),default_capacity=a.capacity,
                       default_rejected=rejected,expanded_requested=int(b.count),expanded_capacity=b.capacity))
    return dict(words=frozen.numel(),independent_cpu_words=oracle.numel(),fallback_requested=count,
                fallback_capacity=plan.capacity,explicit_bytes=plan.explicit_bytes(),m1=m1,
                reversal=True,changed_peers=True,graph=True,offset=True,
                ms={name:timed(method,5) for name,method in {
                    'stock_owned':lambda:rocm_unquantized_gemm_impl(rows,w,None),
                    'integer_center':plan.product,'certificate':plan.certification,
                    'staged':plan.run,'graph':graph.replay}.items()})


def main():
    model,gdn,qkv=map(Path,sys.argv[1:])
    torch.set_num_threads(4)
    out={}
    for rank in (0,1):
        torch.cuda.set_device(rank)
        if not torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx1201"):
            raise ValueError("this certificate run requires gfx1201")
        adverse=controls(False)
        w=checkpoint_weight(model,rank,4)
        q=checkpoint_qkv(model,rank)
        out[rank]=dict(adverse=adverse,gdn=screen(load_gdn(gdn,rank,w),w),
                       main=screen(load_attention(qkv,rank,q),q))
        print(f"rank {rank} completed both descriptor panels", file=sys.stderr, flush=True)
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
