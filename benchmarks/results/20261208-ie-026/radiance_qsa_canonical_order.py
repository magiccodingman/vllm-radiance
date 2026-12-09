"""Order stock-selected compressed blocks by ascending logical index."""

import hashlib
import json
import os
from pathlib import Path

_LENGTHS = {2056, 2164}
_LIMIT = 120
_COUNT = 0


def canonicalize(prefix, prefill, rows, max_seq_len, table, owners, positions,
                 visible, blocks, row_start, row_end, budget, ratio):
    global _COUNT
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not root or not prefill or rows not in _LENGTHS:
        return
    root = Path(root)
    mutate = (root / "qsa-canonical-enabled").is_file()
    observe_membership = (root / "qsa-membership-enabled").is_file()
    if not mutate and not observe_membership:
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
    if _COUNT >= _LIMIT:
        raise ValueError("canonical QSA evidence exceeded the run limit")
    rank = dist.get_rank()
    record = {"rank": rank, "layer": prefix, "rows": rows, "first_competitive": first_competitive,
              "canonical_rows": rows - first_competitive,
              "order": "ascending_logical_index" if mutate else "stock"}
    if observe_membership:
        # Both tensors are bounded by the authenticated competitive tail, at most 113 × 512.
        stock_rows = selected.detach().cpu().contiguous().numpy()
        sorted_rows = ordered.detach().cpu().contiguous().numpy()
        record["stock_order_sha256"] = [hashlib.sha256(row.tobytes()).hexdigest() for row in stock_rows]
        record["membership_sha256"] = [hashlib.sha256(row.tobytes()).hexdigest() for row in sorted_rows]
    if mutate:
        selected.copy_(ordered)
    with (root / f"canonical-rank-{rank}-event-{_COUNT:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _COUNT += 1
