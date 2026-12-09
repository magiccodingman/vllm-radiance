"""Screen pinned MHM contracts on sealed rank-local shared-expert operands."""

import json
from pathlib import Path
import sys

import torch

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16, warm_gpu_median_ms
from shared_gate_screen import read
from verifier_projection_panel import assess_graph


def bits(x):
    return x.detach().cpu().contiguous().view(torch.int16)


def differences(x, y):
    return int((bits(x) != bits(y)).sum())


def screen(captures):
    from bf16_dual_wmma_prefill import launch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1:
        raise ValueError("expected one isolated physical GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not arch.startswith("gfx1201"):
        raise ValueError("unexpected physical GPU")
    result = []
    for rank in (0, 1):
        meta, saved = read(captures, "mixed", rank, torch.device("cuda"))
        solo_meta, solo = read(captures, "solo", rank, torch.device("cuda"))
        rows, weight = saved["input"], saved["weight"]
        focal = meta["row"]
        if (rows.shape != (1418, 2048) or weight.shape != (512, 2048)
                or not 0 <= focal < len(rows) or solo_meta["output_partition"] != [256, 256]
                or meta["output_partition"] != [256, 256] or differences(weight, solo["weight"])
                or differences(rows[focal], solo["input"].flatten())):
            raise ValueError("shared-expert input or weight custody failed")

        def stock(x):
            return rocm_unquantized_gemm_impl(x, weight, None)

        packed_stock_exact = differences(stock(rows), saved["output"]) == 0
        solo_stock_exact = differences(stock(solo["input"]), solo["output"]) == 0
        if not packed_stock_exact or not solo_stock_exact:
            raise ValueError("isolated shared-expert stock control changed")
        positions = [focal] + [i for i in range(17, 49) if i != focal][:31]
        sampled = rows[positions]
        weight_cpu = weight.cpu()
        fp64 = round_fp64_to_bf16(sampled.cpu().double() @ weight_cpu.double().T)
        exact_positions = (0, 5, 17, 31)
        weight_words = bits(weight_cpu).view(torch.uint16).tolist()
        expected_words = []
        for position in exact_positions:
            lhs = bits(sampled[position]).view(torch.uint16).tolist()
            expected_words.append([exact_dot_bf16(lhs, rhs) for rhs in weight_words])
        exact_signed = torch.tensor(expected_words, dtype=torch.int32).to(torch.int16)
        if not torch.equal(bits(fp64[list(exact_positions)]), exact_signed):
            raise ValueError("direct FP64 oracle disagrees with integer adjudicator")
        reference = fp64.to(rows.device)
        controls = {
            "historical_solo_reference_differences": differences(solo["output"], reference[:1]),
            "historical_packed_reference_differences": differences(saved["output"][positions], reference),
            "integer_adjudicated_rows": [positions[i] for i in exact_positions],
            "integer_adjudicated_values": exact_signed.numel(),
        }
        variants = {}
        for mode in ("dual", "group2"):
            def project(x):
                x = x.contiguous()
                out = torch.empty((len(x), len(weight)), device=x.device, dtype=torch.bfloat16)
                launch(mode, x, weight, out, 64)
                return out

            canonical = project(sampled)
            full = project(rows)
            full_reverse = project(rows.flip(0)).flip(0)
            replay = assess_graph(sampled[:8], canonical[:8], project, project)
            variants[mode] = dict(
                reference_differences=differences(canonical, reference),
                integer_reference_differences=int((bits(canonical[list(exact_positions)]) != exact_signed).sum()),
                full_permutation_differences=differences(full, full_reverse),
                full_to_sample_differences=differences(full[positions], canonical),
                single_row_differences=differences(project(sampled[:1]), canonical[:1]),
                graph=replay,
                median_ms={str(len(x)): warm_gpu_median_ms(lambda: project(x))
                           for x in (sampled[:1], sampled[:8], sampled, rows)},
            )
        result.append(dict(rank=rank, focal=focal, controls=controls, variants=variants,
                           stock_ms={str(len(x)): warm_gpu_median_ms(lambda: stock(x))
                                     for x in (sampled[:1], sampled[:8], sampled, rows)}))
    return dict(architecture=arch, authenticated_live_rank_local=True, results=result)


if __name__ == "__main__":
    print(json.dumps(screen(Path(sys.argv[1])), indent=2))
