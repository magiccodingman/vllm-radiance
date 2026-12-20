"""Full finite BF16 exponent-range diagnostic via fixed 2**32 limbs."""

import json
import os

import torch
import triton
import triton.language as tl

from bf16_integer_decode import round_words

LIMBS = 17


@triton.jit
def accumulate_exact(x, w, scratch, valid, n: tl.constexpr, k: tl.constexpr, limbs: tl.constexpr,
                     cells, indexed: tl.constexpr):
    tl.static_assert(k <= 2048)
    cell = tl.program_id(0)
    coordinate = tl.load(cells + cell) if indexed else cell
    lane = tl.arange(0, k)
    a = tl.load(x + coordinate // n * k + lane).to(tl.int32)
    b = tl.load(w + coordinate % n * k + lane).to(tl.int32)
    ea, eb = (a >> 7) & 255, (b >> 7) & 255
    ma = (a & 127) + tl.where(ea == 0, 0, 128)
    mb = (b & 127) + tl.where(eb == 0, 0, 128)
    # Products are integers on the universal BF16 product quantum 2**-266.
    exponent = tl.maximum(ea, 1) + tl.maximum(eb, 1) - 2
    index = exponent >> 5
    shift = exponent & 31
    magnitude = (ma * mb).to(tl.int64) << shift
    low = magnitude & 0xFFFFFFFF
    high = magnitude >> 32
    sign = tl.where((a ^ b) < 0, -1, 1).to(tl.int64)
    carry = tl.full((), 0, tl.int64)
    for limb in range(limbs):
        contributes = tl.where(index == limb, low, 0) + tl.where(index + 1 == limb, high, 0)
        subtotal = tl.sum(contributes * sign, axis=0) + carry
        tl.store(scratch + cell * limbs + limb, subtotal.to(tl.uint32))
        carry = subtotal >> 32
    finite = tl.sum(((ea == 255) | (eb == 255)).to(tl.int32), axis=0) == 0
    tl.store(valid + cell, finite)


@triton.jit
def round_accumulator(scratch, valid, output, limbs: tl.constexpr, block: tl.constexpr):
    cell = tl.program_id(0)
    index = tl.arange(0, block)
    raw = tl.load(scratch + cell * limbs + index, index < limbs, 0)
    sign_word = tl.load(scratch + cell * limbs + limbs - 1)
    negative = (sign_word >> 31) != 0
    nonzero = (raw != 0).to(tl.int32)
    carry = (tl.cumsum(nonzero) - nonzero) == 0
    magnitude = tl.where(negative, ~raw + carry.to(tl.uint32), raw)
    magnitude = tl.where(index < limbs, magnitude, 0)
    peak = tl.max(tl.where(magnitude != 0, index, 0), axis=0)
    start = tl.maximum(peak - 2, 0)
    # Retain up to 96 top magnitude bits and summarize any discarded tail.
    # When there is a discarded tail, final BF16 RNE always shifts by more than one.
    sticky = tl.max(((index < start) & (magnitude != 0)).to(tl.int32), axis=0)
    part0 = tl.sum(tl.where(index == start, magnitude, 0), axis=0)
    part1 = tl.sum(tl.where(index == start + 1, magnitude, 0), axis=0).to(tl.uint64)
    part2 = tl.sum(tl.where(index == start + 2, magnitude, 0), axis=0).to(tl.uint64)
    lo = (part1 << 32) | part0.to(tl.uint64) | sticky.to(tl.uint64)
    hi = part2
    signed_lo = tl.where(negative, -lo, lo)
    signed_hi = tl.where(negative, ~hi + (lo == 0).to(tl.uint64), hi)
    out = round_words(signed_hi, signed_lo, -266 + 32 * start)
    finite = tl.load(valid + cell)
    tl.store(output + cell, tl.where(finite != 0, out, 0x7FC0))


def repair_rejected_cells(x, w, output, *, capacity):
    """Eager diagnostic fallback for the staged oracle's exact rejection word."""
    if (x.ndim != 2 or w.ndim != 2 or x.shape[1] != 2048 or w.shape[1] != 2048
            or output.shape != (x.shape[0], w.shape[0])
            or not x.is_cuda
            or any(t.dtype != torch.bfloat16 or t.device != x.device or not t.is_contiguous()
                   for t in (x, w, output))):
        raise ValueError("unsupported full-range fallback operands")
    raw = output.view(torch.int16).flatten()
    rejected = raw == 0x7FC0
    count = int(rejected.sum().item())
    if count > capacity:
        raise ValueError("full-range fallback exceeds the guarded cell capacity")
    if count == 0:
        return 0

    cells = rejected.nonzero(as_tuple=True)[0].to(torch.int32)
    scratch = torch.empty((count, LIMBS), dtype=torch.uint32, device=x.device)
    valid = torch.empty(count, dtype=torch.uint8, device=x.device)
    rounded = torch.empty(count, dtype=torch.int16, device=x.device)
    accumulate_exact[(count,)](x.view(torch.int16), w.view(torch.int16), scratch, valid,
                               w.shape[0], x.shape[1], LIMBS, cells, True, num_warps=4)
    round_accumulator[(count,)](scratch, valid, rounded, LIMBS, 32, num_warps=1)
    if not bool(torch.isfinite(rounded.view(torch.bfloat16)).all().item()):
        raise ValueError("full-range fallback produced a nonfinite output")
    raw.index_copy_(0, cells.to(torch.int64), rounded)
    return count


def panel(name, lhs, rhs, graph_check=False):
    from bf16_certificate_width_screen import oracle_row, words_as_tensor
    from bf16_integer_tiles import ms
    from invariant_bf16_screen import words

    x, w = words_as_tensor(lhs), words_as_tensor(rhs)
    m, k = x.shape
    n = w.shape[0]
    if m > 8 or n > 64 or k != 2048:
        raise ValueError("diagnostic oracle geometry exceeds the guarded panel")
    scratch = torch.empty((m*n, LIMBS), dtype=torch.uint32, device=x.device)
    valid = torch.empty(m*n, dtype=torch.uint8, device=x.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)

    def operation():
        accumulate_exact[(m*n,)](x.view(torch.int16), w.view(torch.int16), scratch, valid, n, k, LIMBS, valid, False,
                                 num_warps=4)
        round_accumulator[(m*n,)](scratch, valid, out.view(torch.int16), LIMBS, 32, num_warps=1)

    expected = [[oracle_row(a, b)[0] for b in rhs] for a in lhs]
    if graph_check and [row[0] for row in expected[:4]] != [0x3F81, 0xBF81, 0x3F80, 0]:
        raise RuntimeError("extreme fixture must distinguish sticky, tie and signed cases")
    operation()
    if words(out) != expected:
        for r, (actual, reference) in enumerate(zip(words(out), expected, strict=True)):
            for c, (got, want) in enumerate(zip(actual, reference, strict=True)):
                if got != want:
                    raise RuntimeError(f"{name} ({r}, {c}) got {got:#06x}, expected {want:#06x}")
    if graph_check:
        sparse = out.clone()
        sparse_words = sparse.view(torch.int16)
        sparse_words[0, n - 1] = 0x7FC0
        sparse_words[m - 1, 0] = 0x7FC0
        count = 2
        try:
            repair_rejected_cells(x, w, sparse, capacity=count - 1)
        except ValueError as exc:
            if "cell capacity" not in str(exc):
                raise
        else:
            raise RuntimeError("sparse fallback exceeded its cell capacity")
        if repair_rejected_cells(x, w, sparse, capacity=count) != count or words(sparse) != expected:
            raise RuntimeError("sparse full-range fallback differs from the dense oracle")
    graph_ms = None
    if graph_check:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation()
        x[0].neg_()
        graph.replay()
        if words(out)[0] == expected[0]:
            raise RuntimeError("graph failed to observe input sign change")
        x[0].neg_()
        graph.replay()
        if words(out) != expected:
            raise RuntimeError("graph failed to restore exact result")
        graph_ms = ms(graph.replay)
    return dict(name=name, m=m, n=n, k=k, oracle_words=m*n,
                valid_outputs=sum(word != 0x7FC0 for row in expected for word in row),
                focal_words=[row[0] for row in expected[:4]], scratch_bytes=scratch.numel()*scratch.element_size() + valid.numel(),
                operation_ms=ms(operation), graph_ms=graph_ms)


def extreme_panel():
    # A pair of largest finite products cancels. The smallest nonzero
    # product then supplies signed sticky information across span 506.
    k = 2048
    x = [0x7F7F, 0xFF7F, 0x3F80, 0x3B80, 1] + [0] * (k - 5)
    y = [0x7F7F, 0x7F7F, 0x3F80, 0x3F80, 1] + [0] * (k - 5)
    negative = [v ^ 0x8000 if v else 0 for v in x]
    exact_tie = x.copy()
    exact_tie[4] = 0
    zero = [0] * k
    return [x, negative, exact_tie, zero] * 2, [y] * 64


def main():
    from bf16_certificate_width_screen import panels

    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    x, y = extreme_panel()
    print(json.dumps(panel("span_506_sticky_cancellation", x, y, graph_check=True)), flush=True)
    for name, x, y in panels():
        print(json.dumps(panel(name, x, y)), flush=True)


if __name__ == "__main__":
    main()
