"""Redact private selector tensors and independently rank captured scores."""
import json
import math
from pathlib import Path
import stat
import sys

import torch


def load(path):
    st = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(st.st_mode) or st.st_mode & 0o077 or not 0 < st.st_size <= 2 * 1024**2:
        raise ValueError("invalid private selector frame")
    return torch.load(path, map_location="cpu", weights_only=True)


def stable_topk(values, count):
    return sorted(range(len(values)), key=lambda i: (-values[i], i))[:count]


def expand(blocks, position, length, ratio):
    full = [block * ratio + j for block in blocks for j in range(ratio)]
    start = ((position + 1) // ratio) * ratio
    return full + list(range(start, min(position + 1, length)))


def unpack(frame):
    v, m = frame["tensors"], frame["metadata"]
    n = int(v["visible"].item())
    if not 0 < n <= m["columns"]:
        raise ValueError("native visible count out of bounds")
    if any(v["logical-pages"][:n] < 0) or any(v["logical-pages"][:n] >= m["pages"]):
        raise ValueError("invalid page in visible logical columns")
    if not m["stable_sort"]:
        raise ValueError("this reference assumes native stable score/index ranking")
    q = v["query"]
    dt = getattr(torch, m["key_dtype"].removeprefix("torch."))
    keys = v["key-bytes"][:n].contiguous().view(dt)
    scores = [float(x) for x in v["scores"][:n]]
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("nonfinite visible score")
    blocks = [int(x) for x in v["blocks"] if x >= 0]
    selected = [int(x) for x in v["selected"] if x >= 0]
    position = int(v["position"].item())
    length = int(v["sequence-length"].item())
    if position != 12156 or not 0 <= position < length:
        raise ValueError("native selector row ownership or position does not match witness")
    ref = stable_topk(scores, m["block_topk"])
    score_matrix = q.double() @ keys.double().T
    independent = (score_matrix.clamp_min(0).sum(0) / math.sqrt(q.shape[-1])).tolist()
    independent_blocks = stable_topk(independent, m["block_topk"])
    return dict(
        q=q, keys=keys, scores=scores, score_bits=v["scores"][:n].view(torch.int32), blocks=blocks, selected=selected,
        metadata=m, n=n, position=position, length=length,
        owner=int(v["owner"].item()),
        native_blocks_exact=blocks == ref,
        native_expansion_exact=selected == expand(ref, position, length, m["compress_ratio"]),
        fp64_blocks_exact=blocks == independent_blocks,
        fp64_set_delta=len(set(blocks) ^ set(independent_blocks)),
        fp64_max_abs=max(abs(a - b) for a, b in zip(scores, independent, strict=True)),
        kth_margin=(scores[ref[-1]] - sorted(scores, reverse=True)[len(ref)]) if len(ref) < n else None,
    )


def compare(a, b):
    d = min(a["n"], b["n"])
    if a["q"].dtype != b["q"].dtype or a["q"].shape != b["q"].shape:
        raise ValueError("normalized query ABI differs")
    q_changes = int((a["q"].view(torch.int16) != b["q"].view(torch.int16)).sum())
    ka, kb = a["keys"][:d].view(torch.uint8), b["keys"][:d].view(torch.uint8)
    diff = (ka != kb).any(dim=1)
    key_rows = diff.nonzero().flatten().tolist()
    sa, sb = a["scores"][:d], b["scores"][:d]
    score_changes = (a["score_bits"][:d] != b["score_bits"][:d]).nonzero().flatten().tolist()
    swap = set(a["blocks"]) ^ set(b["blocks"])
    changed_scores = [{"logical_block": i, "target_score": sa[i], "verifier_score": sb[i]}
                      for i in sorted(swap) if i < d]
    fixed_keys = None
    if a["n"] == b["n"] and not key_rows:
        shared = a["keys"].double()
        fixed_keys = [
            stable_topk((x["q"].double() @ shared.T).clamp_min(0).sum(0).tolist(),
                        x["metadata"]["block_topk"]) == x["blocks"]
            for x in (a, b)
        ]
    omit = {"q", "keys", "scores", "score_bits", "blocks", "selected"}
    return {
        "arms": [{k: v for k, v in frame.items() if k not in omit} for frame in (a, b)],
        "query_changed_values": q_changes,
        "fp64_selection_with_fixed_keys_exact": fixed_keys,
        "visible_shared": d,
        "compressed_keys_changed_rows": len(key_rows),
        "changed_key_coordinates": key_rows[:32],
        "scores_changed": len(score_changes),
        "max_abs_score_delta": max((abs(x - y) for x, y in zip(sa, sb, strict=True)), default=0),
        "blocks_order_exact": a["blocks"] == b["blocks"],
        "blocks_set_delta": len(swap),
        "selected_tokens_order_exact": a["selected"] == b["selected"],
        "selected_tokens_set_delta": len(set(a["selected"]) ^ set(b["selected"])),
        "boundary_score_changes": changed_scores[:16],
    }


def main(root, fidelity):
    comparisons = []
    for record in json.loads(fidelity.read_text())["fidelity_verified_cross_mode_comparisons"]:
        tags = (record["target"], record["width_three"])
        rank_reports = []
        for rank in (0, 1):
            frames = [unpack(load(root / lane / "captures" / f"{tag}-selector-rank-{rank}.pt"))
                      for lane, tag in zip(("target", "width-three"), tags, strict=True)]
            rank_reports.append(compare(*frames))
        comparisons.append({"tags": tags, "ranks": rank_reports})
    if not comparisons:
        raise ValueError("no probe-fidelity-qualified selector comparisons")
    return comparisons


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
