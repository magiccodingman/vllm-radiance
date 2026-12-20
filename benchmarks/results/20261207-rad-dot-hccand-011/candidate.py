"""Bounded FP64 batched diagnostic; no outputs are returned to the model."""
from pathlib import Path
import json


def evaluate(site, label, rank, actual, linear, low, oracle):
    if label not in ("solo-trace", "mixed-oracle-trace"):
        return
    import torch
    from replay_gemm import ROOT, digest

    weight = linear.weight
    m = actual.shape[0]
    if (tuple(actual.shape) != (1 if label == "solo-trace" else 1418, 8192)
            or tuple(weight.shape) != (272, 8192) or tuple(weight.stride()) != (8192, 1)
            or tuple(actual.stride()) != (8192, 1) or low != 256
            or weight.dtype != torch.bfloat16 or actual.dtype != weight.dtype):
        raise ValueError("HC candidate descriptor or geometry mismatch")
    # FP64 input, weight and result, plus BF16 output. Leave additional
    # headroom for the existing ROCm BLAS workspace and allocator.
    predicted = 8 * (actual.numel() + 256 * 8192 + m * 256) + 2 * m * 256
    free, _ = torch.cuda.mem_get_info(actual.device)
    if free < predicted + 256 * 1024 * 1024:
        raise MemoryError("insufficient free device memory for guarded FP64 comparison")

    def candidate(x):
        return (x.double() @ weight[:low].double().t()).to(torch.bfloat16)

    def check(value, reference):
        delta = value != reference
        indices = delta.nonzero().flatten().tolist()
        return dict(candidate_sha256=digest(value), stock_sha256=digest(reference),
                    changed=len(indices), first_indices=indices[:8])

    projected = candidate(actual)
    focal = check(projected[0], oracle.to(projected.device))
    held_out = None
    if focal["changed"] == 0 and m == 1418 and site == "layer4-attention":
        # The first native peer row. Stock M=1 is a numerical oracle for this
        # captured input, not a claim that we ran a separate peer request.
        held_row = 1
        peer = actual[held_row:held_row + 1]
        solo = linear(peer)[0, :low]
        held_out = {"row": held_row, "input_sha256": digest(peer[0]),
                    "batched_vs_stock": check(projected[held_row], solo),
                    "candidate_solo_vs_stock": check(candidate(peer)[0], solo)}

    def measure(operation):
        values = []
        for _ in range(3):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            operation()
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end))
        return values

    passed = focal["changed"] == 0 and (held_out is None or not any(
        held_out[k]["changed"] for k in ("batched_vs_stock", "candidate_solo_vs_stock")))
    result = dict(site=site, label=label, rank=rank, m=m, predicted_temporary_bytes=predicted,
                  free_device_bytes=free, focal=focal, held_out=held_out, passed=passed,
                  stock_ms=measure(lambda: linear(actual)) if passed else [],
                  candidate_ms=measure(lambda: candidate(actual)) if passed else [])
    path = Path(ROOT) / f"candidate-{site}-{label}-rank{rank}.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    # Coordinate numerical failures across both dedicated ranks after
    # preserving each result. No returned values affect the serving forward.
    ok = torch.tensor(int(passed), device=actual.device)
    torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
    if int(ok) != 1:
        raise ValueError("candidate missed the strict stock solo oracle")
