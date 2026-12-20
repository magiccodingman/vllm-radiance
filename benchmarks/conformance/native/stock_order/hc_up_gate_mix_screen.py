"""Measure native gate-mix sensitivity with authentic gate values and fixed synthetic inputs."""
import argparse
import json
from pathlib import Path

import torch
from hc_up_selective_screen import build_partitioned_candidate
from mhm_live_hc_up import bits, read_capture
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.models.qwen4_exp.amd.ops.hc import hc_gate_mix


def comparison(a, b):
    delta = (a.float() - b.float()).abs()
    differences = bits(a) != bits(b)
    if not torch.isfinite(delta).all():
        raise ValueError("gate mix returned nonfinite data")
    return dict(words=int(differences.sum()), rows=int(differences.any(dim=1).sum()),
                maximum_absolute=float(delta.max()))


@torch.inference_mode()
def screen(root, manifest):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("expected one isolated gfx1201 device")
    reports = []
    for rank in (0, 1):
        weight = read_capture(root, manifest, f"hc-gemm-weight-rank{rank}.pt")
        gpu_weight = weight.cuda()
        captures = [read_capture(root, manifest, f"hc-gemm-1-device-a-resume-rank{rank}-m{m}.pt")
                    for m in (1737, 1738)]
        input_a, input_b = [c["lowrank"][offset:] for offset,c in enumerate(captures)]
        gate_a, gate_b = [c["gate"][offset:] for offset,c in enumerate(captures)]
        for i, c in enumerate(captures):
            if c["spans"] != [(i,1737+i)] or not torch.equal(
                    bits(rocm_unquantized_gemm_impl(c["lowrank"].cuda(),gpu_weight))[i:], bits(c["gate"])[i:]):
                raise ValueError("frozen stock gate failed")
        equal_input = (bits(input_a) == bits(input_b)).all(dim=1)
        different_gate = (bits(gate_a) != bits(gate_b)).any(dim=1)
        focal = torch.where(equal_input & different_gate)[0]
        stable = torch.where(equal_input & ~different_gate)[0][:8]
        if len(focal)!=7 or len(stable)!=8:
            raise ValueError("unexpected gate witness population")
        selected = torch.cat((focal,stable))
        project, _, _ = build_partitioned_candidate(gpu_weight,wide_tiles=True,fused_center=True,output_tile=64)
        exact, _ = certify_tiled_fp64_bf16_projection(input_a[selected],weight,output_tile=2048)
        canonical = [project(c["lowrank"].cuda())[(selected+i).cuda()] for i,c in enumerate(captures)]
        if not all(torch.equal(bits(x),bits(exact)) for x in canonical):
            raise ValueError("canonical gate changed with placement")

        a,b = gate_a[selected].cuda(),gate_b[selected].cuda()
        cells = []
        for seed in (2048, 4096, 8192, 12288):
            random = torch.Generator().manual_seed(seed)
            norm = torch.randn((len(selected), 4, 2048), generator=random)
            norm = (norm * norm.square().mean(dim=-1,keepdim=True).rsqrt()).reshape(len(selected),8192)
            norm = norm.to(device="cuda",dtype=torch.bfloat16)
            out_a,out_b = hc_gate_mix(norm,a,4),hc_gate_mix(norm,b,4)
            candidate_a,candidate_b = [hc_gate_mix(norm,x,4) for x in canonical]
            if (out_a.shape != (len(selected),2048)
                    or comparison(out_a[7:],out_b[7:])["words"]
                    or comparison(candidate_a,candidate_b)["words"]):
                raise ValueError("native gate mix control failed")
            positive = comparison(out_a,hc_gate_mix(norm,a+8,4))
            if not positive["words"]:
                raise ValueError("gate mix sensitivity positive control failed")
            cells.append(dict(seed=seed,stock_a_vs_b=comparison(out_a,out_b),
                              stock_a_vs_canonical=comparison(out_a,candidate_a),
                              stock_b_vs_canonical=comparison(out_b,candidate_b),
                              positive_control=positive))
        reports.append(dict(rank=rank,focal_rows=focal.tolist(),stable_rows=stable.tolist(),
                            stock_gate=comparison(a,b),cells=cells))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.captures, json.loads(args.manifest.read_text())), indent=2))
