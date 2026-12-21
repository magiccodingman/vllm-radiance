"""Rank-local 128-column groups for the authenticated Qwen4 dense planes."""


class RankPlane:
    def __init__(self, weight, rank, sections=None):
        n, k = weight.shape
        if weight.encoding not in (5, 6) or rank not in (0, 1):
            raise ValueError("unsupported encoding or rank")
        if sections is None:
            if k % 256 or n % 128:
                raise ValueError("split would cut a scale group")
            self.shape = n, k // 2
        else:
            if sum(sections) != n or any(s <= 0 or s % 256 for s in sections):
                raise ValueError("invalid column-parallel projection sections")
            self.shape = n // 2, k
        self.encoding = weight.encoding
        self.weight = weight
        self.rank = rank
        self.sections = sections

    def read(self, f, plane):
        if plane not in (0, 1):
            raise ValueError("expected INT8 weights or BF16 scales")
        n, k = self.weight.shape
        stride = k if plane == 0 else k // 64
        raw = memoryview(self.weight.read(f, plane))
        if len(raw) != n * stride:
            raise ValueError("truncated projection plane")
        if self.sections is None:
            half = stride // 2
            start = self.rank * half
            return b"".join(raw[i:i + half] for i in range(start, len(raw), stride))
        out = []
        offset = 0
        for section in self.sections:
            half = section * stride // 2
            start = offset + self.rank * half
            out.append(raw[start:start + half])
            offset += 2 * half
        return b"".join(out)
