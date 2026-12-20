"""Screen the pinned MHM contracts at the authenticated GDN stock contradiction."""
import json
from pathlib import Path
import sys

import torch

from gdn_static_arithmetic import load_gdn_witness
from mhm_live_shared import bits, differences
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16, warm_gpu_median_ms
from verifier_projection_panel import assess_graph


def error_words(value, reference):
    left, right = value.cpu().flatten(), reference.cpu().flatten()
    indices = torch.where(bits(left) != bits(right))[0].tolist()
    return [dict(index=i, value_bits=int(bits(left)[i]) & 0xFFFF,
                 reference_bits=int(bits(right)[i]) & 0xFFFF,
                 absolute_error=abs(float(left[i]) - float(right[i]))) for i in indices]


def screen(model, captures, receipt):
    from bf16_dual_wmma_prefill import launch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1:
        raise ValueError("expected one isolated physical GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not arch.startswith("gfx1201"):
        raise ValueError("unexpected physical GPU")
    reports, collective = [], {}
    for rank, row, weight, stock in load_gdn_witness(model, captures, receipt):
        lhs = bits(row).view(torch.uint16).tolist()
        exact = torch.tensor([exact_dot_bf16(lhs, rhs)
                              for rhs in bits(weight).view(torch.uint16).tolist()],
                             dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        fp64 = round_fp64_to_bf16(row.cpu().double() @ weight.cpu().double().T)
        if differences(fp64, exact):
            raise ValueError("GDN FP64 and exact integer adjudicators disagree")
        peers = torch.stack([row] + [(-1 if i % 2 else 1) * row.roll(i) for i in range(1, 32)])
        isolated = rocm_unquantized_gemm_impl(row[None], weight, None)[0]
        record = dict(rank=rank, integer_values=len(exact),
                      frozen_solo=error_words(stock["solo"], exact),
                      frozen_mixed=error_words(stock["mixed"], exact),
                      isolated_stock=error_words(isolated, exact), variants={})
        for mode in ("dual", "group2"):
            def project(x):
                x = x.contiguous()
                out = torch.empty((len(x), len(weight)), device=x.device, dtype=torch.bfloat16)
                launch(mode, x, weight, out, 64)
                return out

            baseline = project(row[None])[0]
            packed = project(peers)
            replay = assess_graph(peers[:8], packed[:8], project, project)
            record["variants"][mode] = dict(
                focal_error_words=error_words(baseline, exact),
                placement_differences=differences(baseline, packed[0]),
                permutation_differences=differences(packed, project(peers.flip(0)).flip(0)),
                graph=replay,
                candidate_ms=warm_gpu_median_ms(lambda: project(peers)),
            )
            collective.setdefault(mode, []).append(baseline.cpu())
        collective.setdefault("exact_local", []).append(exact)
        collective.setdefault("frozen_solo", []).append(stock["solo"])
        collective.setdefault("frozen_mixed", []).append(stock["mixed"])
        reports.append(record)
    summed = {name: (pair[0].float() + pair[1].float()).bfloat16()
              for name, pair in collective.items()}
    return dict(architecture=arch, operand_scope="authenticated focal row per rank; controlled peers",
                reports=reports, reconstructed_collective={
                    name: error_words(value, summed["exact_local"])
                    for name, value in summed.items() if name != "exact_local"
                })


if __name__ == "__main__":
    print(json.dumps(screen(*map(Path, sys.argv[1:])), indent=2))
