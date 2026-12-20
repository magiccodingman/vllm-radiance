"""Fixed coordinate readback for the authenticated layer-two HC-up witness."""

from hashlib import sha256
import json
from pathlib import Path


MANIFEST = "a12-hcup-stock-consensus-witness.json"
MANIFEST_DIGEST = "9e7ee6e67385ba6e4b16cbbff6c545c556a46d42cb1b87ed3cbd9c9fb6e468da"
LIVE_DIGEST = "366e338e44f4141a765862d2bbba3d95429df36b862ddeb7b8ef4bc6e98818c3"


def authenticated_words(rank, plan_bytes):
    data = Path(__file__).with_name(MANIFEST).read_bytes()
    if sha256(data).hexdigest() != MANIFEST_DIGEST or rank not in (0, 1):
        raise ValueError("HC-up exact-word fixture custody mismatch")
    x = json.loads(data)
    if sha256(plan_bytes).hexdigest() != x["ranks"][rank]["plan_sha256"]:
        raise ValueError("HC-up exact-word fixture belongs to another rank or plan")
    return x["equal_witnesses_both_ranks"]


def verify_operands(witnesses, operand, weight, digest):
    for w in witnesses:
        row, col = w["row"], w["column"]
        if (digest(operand[row:row+1]) != w["input_row_sha256"]
                or digest(weight[col:col+1]) != w["weight_row_sha256"]):
            raise ValueError("HC-up witness row custody mismatch")


def read_words(value, witnesses):
    import torch

    if value.dtype != torch.bfloat16 or value.ndim != 2 or value.shape[1] != 8192:
        raise ValueError("expected BF16 HC-up output")
    rows = torch.tensor([w["row"] for w in witnesses], device=value.device)
    cols = torch.tensor([w["column"] for w in witnesses], device=value.device)
    return [v & 65535 for v in value.view(torch.int16)[rows, cols].cpu().tolist()]


def classify(witnesses, stock, candidate):
    result = []
    for w, before, after in zip(witnesses, stock, candidate, strict=True):
        if before != w["equal_stock_word"]:
            raise ValueError("HC-up witness stock output changed")
        result.append(dict(row=w["row"], column=w["column"], stock=before, candidate=after,
                           exact=w["integer_dot_word"], agrees=after == w["integer_dot_word"]))
    return result
