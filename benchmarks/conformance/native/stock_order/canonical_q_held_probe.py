"""Offline observer for representative held-out packed QSA projection rows."""

from hashlib import sha256
import json
from statistics import median


def capture(indexer, hidden, focal_row, owner, root):
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    layer = indexer.index_qk_proj
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or tuple(layer.weight.shape) != (640, 2048)
            or hidden.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16
            or not hidden.is_contiguous() or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or focal_row not in (94, 1516)):
        raise ValueError("unexpected QSA held-out descriptor")
    q_weight = layer.weight[:512]
    scratch = hidden.clone()

    def fingerprint(value):
        data = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return sha256(data).hexdigest()

    rows = []
    for source in (256, 2048):
        row = hidden[source:source + 1].contiguous()
        one = layer(row)[0][:, :512].cpu()
        exact64 = row.cpu().double() @ q_weight.detach().cpu().double().T
        rounded = exact64.to(torch.bfloat16)
        placements = []
        for destination in (94, 1516):
            scratch[destination].copy_(row[0])
            out = linear_batch_invariant(scratch, q_weight)[destination:destination + 1].cpu()
            delta = (out.double() - exact64).norm()
            norm = exact64.norm()
            placements.append({
                "row": destination, "canonical": fingerprint(out),
                "stock": fingerprint(layer(scratch)[0][destination, :512]),
                "different_from_one": int((out != one).sum()),
                "different_from_rounded_fp64": int((out != rounded).sum()),
                "relative_l2": float(delta / norm) if norm else float(delta),
            })
            scratch[destination].copy_(hidden[destination])
        rows.append({"input": fingerprint(row), "source": source, "placements": placements})

    k_weight = layer.weight[512:]
    gemm = layer.quant_method._gemm_impl
    stock_k = layer(hidden)[0][:, 512:]
    sliced_k = gemm(layer, hidden, k_weight, None)
    stock_k_exact = torch.equal(stock_k, sliced_k)
    k_different_values = int(torch.count_nonzero(stock_k != sliced_k))

    def sample(mode):
        start = torch.cuda.Event(enable_timing=True)
        finish = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(8):
            if mode == "stock":
                output, _ = layer(hidden)
            else:
                if mode == "canonical_with_sliced_k":
                    k = gemm(layer, hidden, k_weight, None)
                else:
                    k = layer(hidden)[0][:, 512:]
                q = linear_batch_invariant(hidden, q_weight)
                output = torch.cat((q, k), dim=-1)
        finish.record()
        finish.synchronize()
        return start.elapsed_time(finish) / 8

    timings = {"stock": [], "canonical_with_stock_k": [], "canonical_with_sliced_k": []}
    for mode in timings:
        sample(mode)
    order = list(timings)
    for idx in range(6):
        for mode in order[idx % len(order):] + order[:idx % len(order)]:
            timings[mode].append(sample(mode))
    rank = torch.distributed.get_rank()
    path = root / f"ie025-held-q-rank{rank}.jsonl"
    with path.open("a") as handle:
        print(json.dumps({"rank": rank, "owner": owner, "shape": list(hidden.shape),
                          "weight": fingerprint(q_weight), "rows": rows,
                          "sliced_k_exact": stock_k_exact, "sliced_k_different": k_different_values,
                          "operation_ms": timings,
                          "median_operation_ms": {k: median(v) for k, v in timings.items()}},
                         allow_nan=False), file=handle)
