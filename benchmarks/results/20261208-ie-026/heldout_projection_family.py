"""Apply exact prepared arithmetic to the admitted held-out projection family."""

import json
import os


LAYER_GROUPS = (range(9, 17), range(17, 28), range(28, 40))
LAYERS = tuple(layer for group in LAYER_GROUPS for layer in group)
QSA_LAYERS = (11, 15, 19, 23, 27, 31, 35, 39)
SHARED_LAYERS = range(22, 40)
WIDTHS = {"qkvz": 6144, "qkv": 4608, "out": 2048, "shared-gate-up": 512}
MAX_WORKSPACE = 64 * 1024**2


def apply(root, packet, slot, layer, kind, inputs, weight, stock, hashes):
    import torch
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor
    from successor_gdn_staged_holdout import digest

    expected_input = "qkv" if layer in QSA_LAYERS else "qkvz"
    if kind == "shared-gate-up":
        admitted = layer in SHARED_LAYERS
    else:
        admitted = layer in LAYERS and kind in (expected_input, "out")
    if not admitted:
        raise ValueError("projection outside the held-out family panel")
    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    width = WIDTHS[kind]
    if (rank not in (0, 1) or packet["graph_mode"] != "NONE" or stop - start != 4
            or (rows, start) not in {(4, 0), (8, 0), (8, 4)}
            or inputs.shape != (rows, 2048) or weight.shape != (width, 2048)
            or stock.shape != (rows, width) or not weight.is_contiguous()
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, stock))):
        raise ValueError("held-out projection left the authenticated geometry")
    weight_hash = digest(weight)
    if weight_hash != hashes[str(layer)][kind][str(rank)]:
        raise ValueError("held-out projection checkpoint weight differs")
    descriptor = Descriptor(CertifiedArithmetic.STAGED, width, 2048, fallback_capacity=4 * width // 8)
    if descriptor.workspace_bytes(4) > MAX_WORKSPACE:
        raise ValueError("held-out projection exceeds the per-site workspace limit")
    focal = inputs[start:stop].contiguous()
    plan = PreparedProjection(descriptor, weight, 4)
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    begin.record()
    exact = plan.run(focal)
    end.record()
    if not torch.isfinite(exact).all().item():
        raise ValueError("held-out projection could not certify an output")
    effective = stock.clone()
    effective[start:stop].copy_(exact)
    if not torch.equal(effective[:start], stock[:start]) or not torch.equal(effective[stop:], stock[stop:]):
        raise ValueError("held-out projection changed a peer row")
    name = f"heldout-family-layer-{layer}-{kind}-rank-{rank}-step-{step:03}"
    fd = os.open(root / f"{name}.raw", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(focal.detach().cpu().view(torch.uint8).numpy().tobytes())
    receipt = dict(layer=layer, kind=kind, rank=rank, step=step, slot=slot, rows=rows,
                   weight_sha256=weight_hash, input_sha256=digest(focal),
                   stock_sha256=digest(stock[start:stop]), effective_sha256=digest(exact),
                   peers_exact=True, prepared_gpu_ms=begin.elapsed_time(end))
    with (root / f"{name}.json").open("x") as stream:
        json.dump(receipt, stream)
    return effective
