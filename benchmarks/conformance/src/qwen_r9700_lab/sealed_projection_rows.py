"""Diagnostic admission and substitution for checkpoint-certified projection rows."""

from hashlib import sha256

import torch


def digest_bf16(value):
    if value.device.type != "cpu" or value.dtype != torch.bfloat16:
        raise ValueError("expected a CPU BF16 projection operand")
    return sha256(value.detach().contiguous().view(torch.uint8).numpy()).hexdigest()


def _require_words(actual, expected, field):
    if (actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16
            or actual.shape != expected.shape
            or not torch.equal(actual.view(torch.int16), expected.view(torch.int16))):
        raise ValueError(f"sealed projection {field} does not match")


def substitute_projection_rows(inputs, output, weight, *, fixture, focal, packed,
                               placement, span, max_rows, mode):
    """Validate all operands before mutating the owned output rows.

    The caller must establish the unique scheduler owner, graph boundary,
    authenticated fixture file and rank before invoking this diagnostic.
    """
    first = placement.get(packed)
    if (mode not in {"disabled", "noop", "canonical"} or first is None
            or focal != slice(first, first + span)
            or inputs.ndim != 2 or output.ndim != 2
            or len(inputs) != packed or len(output) != packed
            or first < 0 or first + span > packed
            or weight.shape != (output.shape[1], inputs.shape[1])
            or any(value.dtype != torch.bfloat16 for value in (inputs, output, weight))
            or not output.is_contiguous()):
        raise ValueError("invalid sealed projection geometry or control")
    offsets = fixture["offsets"]
    if (not isinstance(offsets, list) or not 0 < len(offsets) <= max_rows
            or any(type(offset) is not int for offset in offsets)
            or offsets != sorted(set(offsets)) or not 0 <= offsets[0] <= offsets[-1] < span):
        raise ValueError("invalid sealed projection row order or span")
    if digest_bf16(weight.detach().cpu()) != fixture["weight_sha256"]:
        raise ValueError("sealed projection checkpoint weight does not match")
    indices = torch.tensor([first + offset for offset in offsets], device=output.device)
    stock = output.index_select(0, indices).cpu()
    _require_words(inputs.index_select(0, indices).cpu(), fixture["input"], "input rows")
    _require_words(stock, fixture["stock"][packed], "stock rows")
    canonical = fixture["canonical"]
    if canonical.dtype != torch.bfloat16 or canonical.device.type != "cpu" or canonical.shape != stock.shape:
        raise ValueError("invalid canonical projection result")
    value = canonical if mode == "canonical" else stock
    if mode != "disabled":
        output.index_copy_(0, indices, value.to(device=output.device))
    return digest_bf16(value)
