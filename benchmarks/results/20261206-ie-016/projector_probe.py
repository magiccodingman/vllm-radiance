"""Replay a rank-local query producer using audited live operands."""
import hashlib
import json
import os

import torch
from qwen_r9700_lab.linear_policy_evidence import fp64_bf16_reference, warm_gpu_median_ms
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant


def capture_projection(context, owner, inputs, qk):
    arena, request, row, geometry = context
    layer = owner.index_qk_proj
    if (inputs.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16
            or layer.bias is not None or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or inputs.numel() * inputs.element_size() > 16 * 1024**2
            or not inputs.is_contiguous() or not layer.weight.is_contiguous()):
        raise ValueError("unexpected native indexer projection descriptor")
    arena.record(request, "qsa35:indexer-input", inputs[row], row=row, geometry=geometry)
    arena.record(request, "qsa35:projected-qk", qk[row], row=row, geometry=geometry)
    arena.ie016_projection = inputs.detach(), qk[row].detach(), layer, row, owner.index_n_heads * owner.index_head_dim


def sha(value):
    return hashlib.sha256(value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def drain_projection(arena, path):
    item = getattr(arena, "ie016_projection", None)
    if item is None:
        return
    x, captured, layer, row, q_width = item
    reference = fp64_bf16_reference(x[row], layer.weight)
    stock = lambda: layer(x)[0]
    candidate = lambda: linear_batch_invariant(x, layer.weight)
    native = stock()[row].cpu()
    dense = candidate()[row].cpu()
    serial = linear_batch_invariant(x[row:row + 1], layer.weight)[0].cpu()
    permuted = torch.cat((x[row:row + 1], x[:row], x[row + 1:]))
    moved = linear_batch_invariant(permuted, layer.weight)[0].cpu()
    wrong = linear_batch_invariant(torch.zeros_like(x[row:row + 1]), layer.weight)[0].cpu()
    def count(left, right):
        return int((left.view(torch.int16) != right.view(torch.int16)).count_nonzero())
    result = {
        "rows": x.shape[0], "owner_row": row, "weight_shape": list(layer.weight.shape),
        "input_sha256": sha(x[row]), "captured_q_sha256": sha(captured[:q_width]),
        "captured_k_sha256": sha(captured[q_width:]), "weight_sha256": sha(layer.weight),
        "stock_replay_exact": count(native, captured.cpu()) == 0,
        "canonical_sha256": sha(dense), "canonical_q_sha256": sha(dense[:q_width]),
        "canonical_k_sha256": sha(dense[q_width:]), "canonical_serial_exact": count(dense, serial) == 0,
        "canonical_permuted_owner_exact": count(dense, moved) == 0,
        "wrong_owner_control_detected": count(dense, wrong) > 0,
        "canonical_stock_changes": count(dense, native),
        "canonical_independent_rel_l2": float((dense.float() - reference.float()).norm() / reference.float().norm()),
        "stock_independent_rel_l2": float((native.float() - reference.float()).norm() / reference.float().norm()),
        "stock_ms": warm_gpu_median_ms(stock), "canonical_ms": warm_gpu_median_ms(candidate),
    }
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream, indent=2)
    del arena.ie016_projection
