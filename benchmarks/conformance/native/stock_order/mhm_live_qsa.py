"""Observe pinned MHM arithmetic on a sealed QSA span without replacing outputs."""

from hashlib import sha256
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from bf16_dual_wmma_prefill import launch
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16, warm_gpu_median_ms
from verifier_projection_panel import assess_graph


def bits(value):
    return value.detach().cpu().contiguous().view(torch.int16)


def screen_qsa(indexer, hidden, first, span, owner):
    layer = indexer.index_qk_proj
    weight = layer.weight
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048)) or span != 1424
            or weight.shape != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not hidden.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("unexpected MHM QSA descriptor")
    rows = hidden.narrow(0, first, span)
    cpu_weight = weight.detach().cpu().double()
    exact = round_fp64_to_bf16(F.linear(rows.detach().cpu().double(), cpu_weight))
    exact_bits = bits(exact)
    results = {}
    for mode in ("dual", "group2"):
        def apply_mhm(inputs):
            inputs = inputs.contiguous()
            output = torch.empty((len(inputs), len(weight)), device=inputs.device, dtype=inputs.dtype)
            launch(mode, inputs, weight, output, 64)
            return output

        span_result = apply_mhm(rows)
        data = bits(span_result)
        different = data != exact_bits
        selected = rows[288:320]
        sample = apply_mhm(selected)
        graph = assess_graph(selected[:8], sample[:8], apply_mhm, apply_mhm)
        disagreements = different.nonzero()
        selected_words = disagreements[:32].tolist()
        for row_index, column in selected_words:
            lhs = bits(rows[row_index]).view(torch.uint16).tolist()
            rhs = bits(weight[column]).view(torch.uint16).tolist()
            if exact_dot_bf16(lhs, rhs) != (int(exact_bits[row_index, column]) & 0xFFFF):
                raise ValueError("QSA direct FP64 and exact integer adjudicators disagree")
        error = (span_result.cpu().float() - exact.float()).abs()
        results[mode] = dict(
            output_sha256=sha256(data.numpy().tobytes()).hexdigest(),
            query_errors=int(different[:, :512].sum()),
            key_errors=int(different[:, 512:].sum()),
            query_max_absolute=float(error[:, :512].max()),
            key_max_absolute=float(error[:, 512:].max()),
            first_error_positions=selected_words,
            independently_adjudicated=len(selected_words),
            permutation_differences=int((bits(apply_mhm(rows.flip(0)).flip(0)) != data).sum()),
            sample_differences=int((bits(sample) != data[288:320]).sum()),
            graph=graph,
            isolated_span_ms=warm_gpu_median_ms(lambda: apply_mhm(rows)),
        )
    rank = torch.distributed.get_rank()
    path = Path(f"/width-layer-captures/qsa-mhm-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, rank=rank, span=span, geometry=list(hidden.shape),
                             reference_sha256=sha256(exact_bits.numpy().tobytes()).hexdigest(),
                             variants=results), allow_nan=False), file=out)
