"""Certify and substitute only the four authenticated successor projection rows."""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path

import torch

WIDTHS = {"qkvz": 6144, "qkv": 4608, "out": 2048}
LAYERS = range(17, 40)
QSA_LAYERS = (19, 23, 27, 31, 35, 39)
MAX_WORKSPACE = 64 * 1024**2
TARGET_FORWARD = ContextVar("radiance_successor_target_forward", default=False)


@contextmanager
def target_forward():
    token = TARGET_FORWARD.set(True)
    try:
        yield
    finally:
        TARGET_FORWARD.reset(token)


def digest(tensor):
    data = tensor.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(data.numpy()).hexdigest()


def read_manifest(root, seal):
    payload = (root / "successor-gdn-staged-weights.seal").read_bytes()
    if len(payload) > 12288 or hashlib.sha256(payload).hexdigest() != seal.read_text().strip():
        raise ValueError("staged holdout weight manifest did not authenticate")
    return json.loads(payload)


def apply(root: Path, packet, positions, layer, kind, inputs, weight, stock):
    if not TARGET_FORWARD.get():
        return stock
    seal = root / "target-verifier-successor-gdn-staged-holdout"
    if not seal.is_file():
        return stock
    rank, step, slot = packet["rank"], packet["step"], packet["successor_slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    rows = packet["real_rows"]
    placement = {(4, 0, 5): "solo", (8, 4, 8): "mixed"}.get((rows, start, step))
    width = WIDTHS[kind]
    expected_input_kind = "qkv" if layer in QSA_LAYERS else "qkvz"
    if (layer not in LAYERS or kind not in (expected_input_kind, "out")
            or rank not in (0, 1) or placement is None
            or packet["graph_mode"] != "NONE" or stop - start != 4 or positions != [53, 54, 55, 56]
            or tuple(inputs.shape) != (rows, 2048) or tuple(weight.shape) != (width, 2048)
            or tuple(stock.shape) != (rows, width)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, stock))
            or not weight.is_contiguous()):
        raise ValueError("unsupported staged GDN holdout geometry")
    identity = digest(weight)
    if identity != read_manifest(root, seal)[str(layer)][kind][str(rank)]:
        raise ValueError("staged GDN holdout checkpoint weight mismatch")

    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    descriptor = Descriptor(CertifiedArithmetic.STAGED, width, 2048, fallback_capacity=4 * width // 8)
    workspace = descriptor.workspace_bytes(4)
    if workspace > MAX_WORKSPACE:
        raise ValueError("staged GDN holdout exceeds the per-site workspace cap")
    focal = inputs[start:stop].contiguous()
    plan = PreparedProjection(descriptor, weight, 4)
    start_event = torch.cuda.Event(enable_timing=True)
    stop_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    exact = plan.run(focal)
    stop_event.record()
    if not torch.isfinite(exact).all().item():
        raise ValueError("staged GDN holdout could not certify a focal output")
    effective = stock.clone()
    effective[start:stop].copy_(exact)
    peers_exact = torch.equal(effective[:start], stock[:start]) and torch.equal(effective[stop:], stock[stop:])
    if not peers_exact:
        raise ValueError("staged GDN holdout changed peer rows")
    receipt = {
        "layer": layer, "kind": kind, "rank": rank, "step": step, "placement": placement,
        "positions": positions, "weight_sha256": identity, "workspace_bytes": workspace,
        "input_sha256": [digest(row) for row in focal],
        "stock_sha256": [digest(row) for row in stock[start:stop]],
        "effective_sha256": [digest(row) for row in effective[start:stop]],
        "other_rows_exact": peers_exact, "prepared_gpu_ms": start_event.elapsed_time(stop_event),
    }
    base = root / f"successor-gdn-staged-{layer}-{kind}-rank-{rank}"
    fd = os.open(base.with_suffix(".raw"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(focal.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    with base.with_suffix(".json").open("x") as stream:
        json.dump(receipt, stream)
    return effective


def apply_next_wire_gdn2(root, packet, position, inputs, weight, stock, *, block=2, kind="qkvz"):
    """Test one first-query rank-zero QKVZ row on the frozen position-56 witness."""
    rank, step, slot = (packet[key] for key in ("rank", "step", "next_wire_slot"))
    sections = {2: {0: (slice(0, 4096), slice(4096, None))},
                14: {0: (slice(0, 4096), slice(4096, None)),
                     1: (slice(4096, None), slice(0, 4096))}}
    sections[18] = {0: sections[2][0], 1: sections[2][0]}
    sections[38] = {0: sections[14][1]}
    sections[22] = {0: sections[2][0], 1: sections[2][0]}
    sections[20] = {0: sections[14][1], 1: sections[2][0]}
    if kind == "shared":
        if (block, rank) != (37, 0):
            return stock
        selected, untouched = slice(None), slice(0, 0)
    elif kind == "out":
        if (block, rank) not in {(18, 1), (19, 0), (20, 0), (25, 1), (29, 0), (29, 1)}:
            return stock
        selected, untouched = slice(None), slice(0, 0)
    else:
        if rank not in sections[block]:
            return stock
        selected, untouched = sections[block][rank]
    width = {"shared": 512, "out": 2048, "qkvz": 6144}[kind]
    stem = f"next-wire-gdn{block}-causal" + (f"-{kind}" if kind != "qkvz" else "")
    guard_stem = stem if block == 2 else f"{stem}-rank-{rank}"
    raw = (root / f"{guard_stem}.config").read_bytes()
    if len(raw) > 4096 or hashlib.sha256(raw).hexdigest() != (root / f"{guard_stem}.seal").read_text():
        raise ValueError("position-56 QKVZ reference seal mismatch")
    guard = json.loads(raw)
    rows = packet["real_rows"]
    first = packet["query_starts"][slot]
    if (packet["graph_mode"] != "NONE" or position != 56 or step != guard["step"]
            or rows != guard["rows"] or slot != guard["slot"] or first != guard["first"]
            or inputs.shape != (rows, 2048) or weight.shape != (width, 2048)
            or stock.shape != (rows, width)
            or any(x.dtype != torch.bfloat16 or x.device != inputs.device for x in (inputs, weight, stock))):
        raise ValueError("position-56 QKVZ descriptor or placement changed")
    focal = inputs[first:first + 1].contiguous()
    native = stock[first:first + 1]
    actual = {"input_sha256": digest(focal), "weight_sha256": digest(weight),
              "stock_sha256": digest(native)}
    changed = {key: {"expected": guard[key], "observed": value}
               for key, value in actual.items() if guard[key] != value}
    if changed:
        raise ValueError(f"position-56 Block {block} {kind} rank {rank} guard changed: {changed}")

    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    descriptor = Descriptor(CertifiedArithmetic.STAGED, width, 2048, fallback_capacity=width // 8)
    if not 0 < descriptor.workspace_bytes(1) <= MAX_WORKSPACE:
        raise ValueError("position-56 QKVZ scratch exceeds its cap")
    plan = PreparedProjection(descriptor, weight, 1)
    exact = plan.run(focal)
    if not torch.isfinite(exact).all().item():
        raise ValueError("position-56 QKVZ arithmetic could not certify the focal row")
    # The disputed region is Q/K/V. Keep the original Z output and all other rows.
    effective = stock.clone()
    effective[first:first + 1, selected].copy_(exact[:, selected])
    preserved = (torch.equal(effective[:first], stock[:first])
                 and torch.equal(effective[first + 1:], stock[first + 1:])
                 and torch.equal(effective[first, untouched], stock[first, untouched]))
    if not preserved:
        raise ValueError("position-56 QKVZ replay changed the untouched section or another row")
    path = root / f"{stem}-rank-{rank}.pt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(dict(inputs=focal.cpu(), stock=native.cpu(), exact=exact.cpu()), stream)
    with (root / f"{stem}-rank-{rank}.json").open("x") as stream:
        json.dump(dict(step=step, rank=rank, slot=slot, position=position,
                       weight_sha256=guard["weight_sha256"], effective_sha256=digest(effective[first]),
                       **({"preserved_other_rows_and_z": True} if block == 2 else
                          {"preserved_other_rows_and_section": True,
                           "section": kind if kind != "qkvz" else "z" if (block, rank) in {(14, 1), (20, 0), (38, 0)} else "qkv"}),
                       workspace_bytes=descriptor.workspace_bytes(1)), stream)
    return effective
