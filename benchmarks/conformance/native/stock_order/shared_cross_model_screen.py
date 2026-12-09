"""Replay portable shared-down arithmetic using a retained Qwen3.5 activation capture."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from qsa_exact_operation_panel import digest
from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, warm_gpu_median_ms
from selective_fp64_device import round_certified
from tp1_projection_screen import read_projection_weight
from verifier_projection_panel import assess_graph


def certify(inputs, weight):
    output, audit = certify_fp64_bf16_projection(inputs, weight)
    if audit["failed_coordinates"]:
        raise ValueError("checkpoint-backed Qwen3.5 reference failed certification")
    return output


def swap(value):
    return torch.cat((value[len(value)//2:],value[:len(value)//2]))


def differences(a, b):
    return int((a.cpu().view(torch.int16) != b.cpu().view(torch.int16)).sum())


def screen_geometries(rows, weight, oracle, stock, exact):
    """Compare the same owned rows at decode widths with disjoint peers."""
    from qsa_exact_operation_panel import build_partitioned_exact_projection
    from selective_fp64_device import reround_compact

    partitioned, _, _ = build_partitioned_exact_projection(weight, masked_recompute=reround_compact)
    results = []
    # Four distinct focal rows keep the test bounded and separate logical row from placement.
    focal = (0, 63, 127, 255)
    for width in (1, 4, 8, 16):
        diffs = {route: [] for route in ("stock", "direct", "partitioned")}
        for index in focal:
            for end, peers in ((False, range(1, width)), (True, range(191, 190 + width))):
                indices = [*peers, index] if end else [index, *peers]
                position = width - 1 if end else 0
                actual = rows[indices]
                for name, project in (("stock", stock), ("direct", exact), ("partitioned", partitioned)):
                    diffs[name].append(differences(project(actual)[position], oracle[index]))
        operand = rows[:width]
        changed = rows[128:128 + width]
        target = oracle[:width].cuda()
        record = dict(width=width, focal_reference_differences=diffs,
                      stock_ms=warm_gpu_median_ms(lambda:stock(operand)),
                      direct_ms=warm_gpu_median_ms(lambda:exact(operand)),
                      partitioned_ms=warm_gpu_median_ms(lambda:partitioned(operand)))
        if width in (8,16):
            record["graph"] = {
                name: assess_graph(operand,target,project,project,changed=changed)
                for name,project in (("direct",exact),("partitioned",partitioned))
            }
        results.append(record)
    return results


def screen(model, capture, metadata, *, geometry=False):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise ValueError("expected one isolated gfx1201")
    retained = json.loads(metadata.read_text())["capture_metadata"]
    expected, = [row for row in retained if row["world_rank"] == 0 and row["tensor_rows"] == 4096]
    if capture.stat().st_mode & 0o077 or not 0 < capture.stat().st_size <= 48 * 1024**2:
        raise ValueError("historical input custody failed")
    if json.loads(capture.with_suffix(".json").read_text()) != expected:
        raise ValueError("historical metadata differs from the retained grouped witness")
    with capture.open("rb") as stream:
        sealed = file_digest(stream, "sha256").hexdigest()
    with safe_open(capture, framework="pt", device="cpu") as source:
        hidden = source.get_slice("hidden")
        if hidden.get_shape() != [4096, 2048]:
            raise ValueError("unexpected historical MoE input geometry")
        end = expected["row"] + 1
        inputs = hidden[end - 256:end].contiguous()
    if inputs.dtype != torch.bfloat16:
        raise ValueError("expected BF16 historical MoE input")
    index_bytes = (model/"model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    gate_key = "model.language_model.layers.0.mlp.shared_expert_gate.weight"
    gate = read_projection_weight(model,index,gate_key)
    ig, wg = inputs.cuda(),gate.cuda()
    reports=[]
    for layer in (0, 12, 24):
        prefix=f"model.language_model.layers.{layer}.mlp.shared_expert."
        gate_proj, up, down = [read_projection_weight(model,index,prefix+name+".weight")
                               for name in ("gate_proj","up_proj","down_proj")]
        if gate_proj.shape != (512, 2048) or up.shape != gate_proj.shape or down.shape != (2048,512):
            raise ValueError("unexpected older Qwen shared descriptor")
        activation = (F.silu(certify(inputs,gate_proj)) * certify(inputs,up)).contiguous()
        for shard, (x,w) in enumerate([(activation,down), *zip(activation.split(256,dim=1),down.split(256,dim=1),strict=True)]):
            x,w=x.contiguous(),w.contiguous()
            expected=certify(x,w)
            rows,weights=x.cuda(),w.cuda()
            w64=weights.double()
            def stock(value):
                return rocm_unquantized_gemm_impl(value,weights,None)
            def exact(value):
                return round_certified(F.linear(value.double(),w64))
            baseline=stock(rows)
            reverse=swap(stock(swap(rows)))
            a,b=exact(rows),swap(exact(swap(rows)))
            reports.append(dict(layer=layer,shard=("full","rank0","rank1")[shard],
                                shape=list(w.shape),weight_sha256=digest(w),input_sha256=digest(x),
                                stock_sha256=digest(baseline),repacked_stock_sha256=digest(reverse),
                                stock_order_differences=differences(baseline,reverse),
                                reference_sha256=digest(expected),
                                candidate_differences=[differences(a,expected),differences(b,expected)],
                                graph=assess_graph(rows,expected.cuda(),exact,exact,changed=swap(rows)),
                                stock_ms=warm_gpu_median_ms(lambda:stock(rows)),
                                candidate_ms=warm_gpu_median_ms(lambda:exact(rows))))
            if geometry:
                reports[-1]["geometries"] = screen_geometries(rows,weights,expected,stock,exact)
    from selective_fp64_device import scalar_projection

    gate_ref=certify(inputs,gate)
    scalar_a,scalar_b=scalar_projection(ig,wg),swap(scalar_projection(swap(ig),wg))
    stock_a=rocm_unquantized_gemm_impl(ig,wg,None)
    stock_b=swap(rocm_unquantized_gemm_impl(swap(ig),wg,None))
    return dict(source_capture_sha256=sealed, checkpoint_index_sha256=sha256(index_bytes).hexdigest(),
                hidden_sha256=digest(inputs),reports=reports,
                scalar=dict(weight_sha256=digest(gate),stock_order_differences=differences(stock_a,stock_b),
                            candidate_differences=[differences(scalar_a,gate_ref),differences(scalar_b,gate_ref)]))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("model","capture","metadata"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--geometry", action="store_true")
    args=parser.parse_args()
    print(json.dumps(screen(args.model,args.capture,args.metadata,geometry=args.geometry),indent=2,allow_nan=False))
