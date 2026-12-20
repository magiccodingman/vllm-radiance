"""TP1 or rank-local TP2. Serial stream, no CPU decisions or unbounded graph allocations."""

import torch
import triton
import triton.language as tl


@triton.jit
def _choose(OFF, SCORE, STATE, BACK, PLAN, GE, GO, DE, DO, STATS):
    i = tl.arange(0, 256)
    active = tl.load(OFF + i + 1) > tl.load(OFF + i)
    state = tl.load(STATE + i)
    heat = tl.load(SCORE + i) * 0.97 + active.to(tl.float32)
    tl.store(SCORE + i, heat)
    # -1 fixed, 0 host, 1 evictable. No active row may be evicted.
    miss = (state == 0) & active
    src = tl.where(miss, heat, -1.0)
    dst = tl.where((state == 1) & ~active, heat, 1.0e6)
    best = tl.argmax(src, 0)
    victim = tl.argmin(dst, 0)
    do_move = tl.max(src, 0) > tl.min(dst, 0) + 1.0
    tl.store(STATS, tl.load(STATS) + tl.sum(miss.to(tl.int32), 0))
    tl.store(STATS + 1, tl.load(STATS + 1) + do_move.to(tl.int32))
    tl.store(STATS + 2, tl.load(STATS + 2) + 1)
    tl.store(PLAN, do_move.to(tl.int64))
    if do_move:
        tl.store(STATE + best, 1)
        tl.store(STATE + victim, 0)
        for p in tl.static_range(2):
            even = GE if p == 0 else DE
            odd = GO if p == 0 else DO
            slot = tl.where(
                (victim & 1) == 0,
                tl.load(even + victim // 2),
                tl.load(odd + victim // 2),
            )
            orig = tl.load(BACK + p * 256 + victim)
            tl.store(PLAN + 1 + p * 2, tl.load(BACK + p * 256 + best))
            tl.store(PLAN + 2 + p * 2, slot)
            tl.store(even + victim // 2, orig, mask=(victim & 1) == 0)
            tl.store(odd + victim // 2, orig, mask=(victim & 1) == 1)
            tl.store(even + best // 2, slot, mask=(best & 1) == 0)
            tl.store(odd + best // 2, slot, mask=(best & 1) == 1)


@triton.jit
def _move(PLAN, GATE_WORDS: tl.constexpr, DOWN_WORDS: tl.constexpr):
    if tl.load(PLAN) != 0:
        pid = tl.program_id(0)
        for p in tl.static_range(2):
            n = GATE_WORDS if p == 0 else DOWN_WORDS
            source = tl.load(PLAN + 1 + 2 * p).to(tl.pointer_type(tl.int64))
            target = tl.load(PLAN + 2 + 2 * p).to(tl.pointer_type(tl.int64))
            for j in range(pid * 256, n, 256 * 256):
                i = j + tl.arange(0, 256)
                tl.store(
                    target + i, tl.load(source + i, mask=i < n, other=0), mask=i < n
                )


class Migration:
    def __init__(self, cold, optional, device, tp=1):
        # Include the 512-byte per-expert packing header on each rank.
        if tp not in (1, 2):
            raise ValueError("unsupported migration partition")
        self.sizes = (1311232, 655872) if tp == 1 else (655872, 328192)
        self.down_k = 512 // tp
        if not cold or len(optional) != 32 or cold & optional:
            raise ValueError("invalid movable set")
        self.optional = optional
        self.back = torch.zeros((2, 256), dtype=torch.int64, device=device)
        self.score = torch.zeros(256, dtype=torch.float32, device=device)
        self.state = torch.tensor(
            [0 if i in cold else 1 if i in optional else -1 for i in range(256)],
            dtype=torch.int32,
            device=device,
        )
        self.stats = torch.zeros(3, dtype=torch.int32, device=device)
        self.plan = torch.zeros(5, dtype=torch.int64, device=device)
        self.n = 0

    def add(self, ids, mapped):
        if self.n >= 2 or not mapped.is_contiguous() or mapped.dtype != torch.uint8 or mapped.shape != (
            len(ids),
            self.sizes[self.n],
        ):
            raise ValueError("unrecognized packed geometry")
        ptrs = [0] * 256
        for i, t in zip(ids, mapped, strict=True):
            ptrs[i] = t.data_ptr()
        self.back[self.n].copy_(
            torch.tensor(ptrs, dtype=torch.int64, device=mapped.device)
        )
        self.n += 1

    def update(self, offsets, tables):
        if self.n != 2 or offsets.numel() != 257:
            raise ValueError("incomplete migration tables")
        _, gate = tables[2048]
        _, down = tables[self.down_k]
        _choose[(1,)](
            offsets,
            self.score,
            self.state,
            self.back,
            self.plan,
            gate[0],
            gate[2],
            down[0],
            down[2],
            self.stats,
            num_warps=4,
        )
        _move[(256,)](self.plan, self.sizes[0] // 8, self.sizes[1] // 8, num_warps=2)
