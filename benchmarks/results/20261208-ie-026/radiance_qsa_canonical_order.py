"""Order stock-selected compressed blocks by ascending logical index."""

import hashlib
import json
import os
from pathlib import Path

_LENGTHS = {2056, 2164}
_LIMIT = 120
_COUNT = 0
_DECODE_EVENTS = 0


def ordered_competitive_blocks(blocks, visible):
    """Device-only traversal control for grouped rows and graph replay."""
    import torch

    if blocks.ndim != 2 or visible.shape != (blocks.shape[0],):
        raise ValueError("QSA traversal requires one visible count per selection row")
    ordered = torch.sort(blocks, dim=-1).values
    return torch.where(visible[:, None] > blocks.shape[1], ordered, blocks)


def canonical_competitive_prefill(blocks, visible, scores):
    """Use exact score ranking, then logical order, on competitive rows."""
    import torch

    if (blocks.ndim != 2 or visible.shape != (blocks.shape[0],)
            or scores.ndim != 2 or scores.shape[0] != blocks.shape[0]):
        raise ValueError("QSA prefill tensors have incompatible row geometry")
    if scores.shape[1] <= blocks.shape[1]:
        return blocks
    columns = torch.arange(scores.shape[1], device=scores.device)
    valid = columns[None, :] < visible[:, None]
    # Stable descending rank uses increasing block ID at a score tie.
    # Visible columns form a prefix, so they also win valid -inf ties.
    ranked = torch.argsort(scores.masked_fill(~valid, float("-inf")), dim=-1,
                           descending=True, stable=True)
    selected = torch.sort(ranked[:, :blocks.shape[1]], dim=-1).values.to(blocks.dtype)
    return torch.where(visible[:, None] > blocks.shape[1], selected, blocks)


def canonicalize_decode(root, prefix, table, owners, positions, visible, blocks, budget, ratio):
    """Fix the sparse traversal order while retaining the stock M1 block set."""
    global _DECODE_EVENTS
    import torch
    import torch.distributed as dist

    position = int(positions[0].item())
    if not 2051 <= position <= 2195:
        return
    if (not prefix.startswith("language_model.model.layers.") or not prefix.endswith(".self_attn.indexer")
            or torch.cuda.is_current_stream_capturing() or table.shape[0] != 1
            or int(owners[0].item()) != 0 or (budget, ratio) != (2048, 4)
            or blocks.shape != (1, 512) or int(visible[0].item()) != (position + 1) // ratio
            or _DECODE_EVENTS >= 1920):
        raise ValueError("canonical QSA decode descriptor rejected")
    ordered = torch.sort(blocks, dim=-1).values
    if not (0 <= int(ordered[0, 0].item()) <= int(ordered[0, -1].item()) < int(visible[0].item())):
        raise ValueError("canonical QSA decode index outside visible blocks")
    if bool((ordered[:, 1:] == ordered[:, :-1]).any().item()):
        raise ValueError("canonical QSA decode found duplicate blocks")
    changed = not torch.equal(blocks, ordered)
    blocks.copy_(ordered)
    if position in (2056, 2057, 2164, 2165):
        rank = dist.get_rank()
        with (root / f"decode-order-rank-{rank}.jsonl").open("a") as out:
            print(json.dumps({"layer": prefix, "position": position, "rank": rank,
                              "changed_order": changed}), file=out)
    _DECODE_EVENTS += 1


def canonicalize(prefix, prefill, rows, max_seq_len, table, owners, positions,
                 visible, blocks, row_start, row_end, budget, ratio, logits=None):
    global _COUNT
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not root:
        return
    root = Path(root)
    if not prefill:
        if rows == 1 and (root / "qsa-decode-order-enabled").is_file():
            canonicalize_decode(root, prefix, table, owners, positions, visible, blocks, budget, ratio)
        return
    if rows not in _LENGTHS:
        return
    mutate = (root / "qsa-canonical-enabled").is_file()
    tie_break = (root / "qsa-tie-break-enabled").is_file()
    observe_membership = (root / "qsa-membership-enabled").is_file()
    if not mutate and not observe_membership and not tie_break:
        return
    import torch
    import torch.distributed as dist

    if (not prefix.startswith("language_model.model.layers.")
            or not prefix.endswith(".self_attn.indexer")
            or torch.cuda.is_current_stream_capturing()
            or max_seq_len != rows or table.shape[0] != 1
            or (budget, ratio, row_start, row_end) != (2048, 4, 0, rows)
            or blocks.shape != (rows, 512)):
        raise ValueError("canonical QSA prefill descriptor rejected")
    if not torch.equal(positions, torch.arange(rows, device=positions.device, dtype=positions.dtype)):
        raise ValueError("expected complete fresh-prefill logical positions")
    if bool(torch.any(owners != 0).item()):
        raise ValueError("canonical QSA requires a single request")
    first_competitive = budget + ratio - 1
    if not torch.equal(visible[first_competitive:], (positions[first_competitive:] + 1) // ratio):
        raise ValueError("competitive QSA visibility differs from fresh-prefill geometry")
    selected = blocks[first_competitive:]
    ordered = torch.sort(selected, dim=-1).values
    if bool(torch.any((ordered[:, 0] < 0) | (ordered[:, -1] >= visible[first_competitive:])).item()):
        raise ValueError("stock QSA selection contains an invalid index")
    if bool(torch.any(ordered[:, 1:] == ordered[:, :-1]).item()):
        raise ValueError("stock QSA selection contains duplicate indices")
    if tie_break:
        if not mutate or logits is None or logits.shape[0] != rows:
            raise ValueError("tie policy requires the matched canonical prefill trial")
        scores = logits[first_competitive:]
        columns = torch.arange(scores.shape[1], device=scores.device)
        valid = columns[None, :] < visible[first_competitive:, None]
        if bool(torch.any(valid & ~torch.isfinite(scores)).item()):
            raise ValueError("tie trial requires finite visible scores")
        # Stable score sorting matches the existing invariant-KV tie rule.
        # Ascending logical IDs then give the same attention order as the sort-only control.
        ranked = torch.argsort(scores.masked_fill(~valid, float("-inf")), dim=1,
                               descending=True, stable=True)
        canonical = torch.sort(ranked[:, :selected.shape[1]], dim=1).values
        if not torch.equal(scores.gather(1, canonical).sort(dim=1).values,
                           scores.gather(1, ordered.long()).sort(dim=1).values):
            raise ValueError("tie policy would alter the stock-selected score multiset")
    else:
        canonical = ordered
    if _COUNT >= _LIMIT:
        raise ValueError("canonical QSA evidence exceeded the run limit")
    rank = dist.get_rank()
    record = {"rank": rank, "layer": prefix, "rows": rows, "first_competitive": first_competitive,
              "canonical_rows": rows - first_competitive,
              "order": "ascending_logical_index" if mutate else "stock",
              "score_ties": "ascending_logical_index" if tie_break else "stock"}
    if tie_break:
        record["membership_changed_rows"] = (
            (canonical != ordered).any(dim=1).nonzero().flatten() + first_competitive
        ).tolist()
    if observe_membership:
        # Both tensors are bounded by the authenticated competitive tail, at most 113 × 512.
        stock_rows = selected.detach().cpu().contiguous().numpy()
        sorted_rows = ordered.detach().cpu().contiguous().numpy()
        record["stock_order_sha256"] = [hashlib.sha256(row.tobytes()).hexdigest() for row in stock_rows]
        record["membership_sha256"] = [hashlib.sha256(row.tobytes()).hexdigest() for row in sorted_rows]
    if mutate:
        selected.copy_(canonical)
    with (root / f"canonical-rank-{rank}-event-{_COUNT:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _COUNT += 1
