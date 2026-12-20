"""Bounded, read-only QSA snapshots for one real decode row under graph replay."""
from hashlib import sha256
import json
import os
from pathlib import Path

layer = None
slots = {}
geometry = {}
layers = set(range(3, 40, 4))


def snapshot(scores, visible, blocks, positions, owners):
    import torch
    if layer not in layers or scores.shape[0] != 1 or blocks.shape != (1, 512):
        raise ValueError("unexpected QSA descriptor")
    if layer not in slots:
        slots[layer] = (scores.new_empty(736), blocks.new_empty(512),
                        positions.new_full((1,), -1), visible.new_empty(1), owners.new_empty(1))
    geometry[layer] = (scores.shape[1], scores.stride(0))
    s, b, p, v, o = slots[layer]
    width = min(scores.shape[1], 736)
    s[:width].copy_(scores[0, :width])
    b.copy_(blocks[0])
    v.copy_(visible)
    o.copy_(owners)
    p.copy_(positions)


def membership(scores, blocks):
    import math
    if (not 512 < len(scores) <= 736 or not all(math.isfinite(s) for s in scores)
            or len(blocks) != 512 or blocks != sorted(set(blocks))
            or min(blocks) < 0 or max(blocks) >= len(scores)):
        raise ValueError("invalid competitive row")
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    cut = scores[ranked[511]]
    tied = [i for i, s in enumerate(scores) if s == cut]
    chosen = set(blocks)
    return dict(ties=tied, selected_ties=sorted(chosen.intersection(tied)),
                canonical_delta=len(chosen.difference(ranked[:512])),
                lower_selected=sum(scores[i] < cut for i in blocks),
                higher_missing=sum(s > cut and i not in chosen for i, s in enumerate(scores)))


def validate(stamp, position, owner, visible):
    if not (stamp == position and owner == 0 and visible == (position+1)//4 and 2918 <= position <= 2923):
        raise ValueError("stale or misowned QSA row")


def digest(x):
    import torch
    return sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def replay(s, count, columns, stride):
    # Only the valid prefix is an operand. Vary the invisible tail independently.
    from vllm import _custom_ops as ops
    import torch
    if not (count <= columns <= stride <= 65536 and s.dtype == torch.float32):
        raise ValueError("score geometry")
    x = torch.empty_strided((1, columns), (stride, 1), device=s.device, dtype=s.dtype)
    visible = torch.tensor([count], dtype=torch.int32, device=s.device)
    rows = torch.empty((128, 512), dtype=torch.int32, device=s.device)
    tests = []
    for fill in (-1.e6, 1.e6):
        x.fill_(fill)
        x[0, :count].copy_(s[:count])
        if digest(x[0,:count]) != digest(s[:count]):
            raise ValueError("changed replay input")
        for i in range(len(rows)):
            ops.top_k_per_row_decode(x, 1, visible, rows[i:i+1], 1, stride, 1, 512)
        ordered = rows.sort(dim=1).values.cpu()
        patterns, freq = torch.unique(ordered, dim=0, return_counts=True)
        tests.append(dict(fill=fill, patterns=[dict(count=int(n), ids=digest(row),
            **membership(s[:count].tolist(),row.tolist())) for n,row in zip(freq,patterns)]))
    return dict(columns=columns, stride=stride, tests=tests)


def observe(batch, logits, hidden, sharded, aux=None):
    if len(batch.req_ids) != 1 or int(batch.prefill_len_np[0]) != 181:
        return
    n = int(batch.seq_lens_cpu_upper_bound[0])
    if not 2919 <= n <= 2924:
        return
    import torch
    rank = torch.distributed.get_rank()
    if (sharded or torch.distributed.get_world_size() != 2 or set(slots) != layers
            or hidden.shape != (1, 2048) or logits.ndim != 2 or len(logits) != 1
            or list(batch.cu_num_logits_np) != [0, 1] or list(batch.query_start_loc_np[:2]) != [0, 1]
            or len(batch.logits_indices) != 1 or int(batch.logits_indices[0]) != 0
            or int(batch.positions[0]) != n-1):
        raise ValueError("unexpected single decode")
    root = Path("/ie027-trace")
    mode = (root/"enabled").read_text().strip()
    if mode not in {"full", "a", "b", "c", "d"}:
        raise ValueError("unexpected marker")
    data = {}
    for k, (s, b, p, v, o) in sorted(slots.items()):
        count = int(v[0])
        validate(int(p[0]), n-1, int(o[0]), count)
        p.fill_(-1)
        data[k] = dict(scores=digest(s[:count]), ids=digest(b),
                       **membership(s[:count].tolist(), b.tolist()))
        if mode == "full" and len(data[k]["ties"]) > 1:
            data[k]["replay"] = replay(s, count, *geometry[k])
    with (root/f"{mode}-{rank}-{n-1}.json").open("x") as f:
        json.dump(dict(pos=n-1, rank=rank, sites=data, hidden=digest(hidden), logits=digest(logits)), f)
