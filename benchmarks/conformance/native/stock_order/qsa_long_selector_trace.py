"""Capture logical selector inputs for the two sealed long-prefill tails."""
from hashlib import sha256
import json

from qsa_long_boundary_trace import LAST_ROWS
from qsa_prefill_owner_audit import ROOT


_STATE = {}


def reset(scope):
    if scope is not None:
        for _, hits, _ in _STATE.get(scope["size"], {}).values():
            hits.zero_()


def observe(row_start, q, cache, table, token_to_req, positions, lengths, visible, scores, backend):
    import torch

    size, columns = q.size(0), scores.size(1)
    if size not in LAST_ROWS:
        return
    page_size = cache.size(1)
    if not 0 < columns <= table.size(1) * page_size or columns * cache.size(-1) * cache.element_size() > 1024**2:
        raise ValueError("long selector columns exceed the bounded cache witness")
    logical = torch.arange(columns, dtype=torch.long, device=q.device)
    page_column, offsets = logical // page_size, logical % page_size
    for row in LAST_ROWS[size]:
        if not row_start <= row < row_start + scores.size(0):
            continue
        local = row - row_start
        request = token_to_req[row:row + 1].long()
        pages = table.index_select(0, request).reshape(-1).index_select(0, page_column)
        values = dict(
            key_bytes=cache.view(torch.uint8)[pages.long().clamp(0, cache.size(0) - 1), offsets, 0],
            scores=scores[local],
            geometry=torch.cat((positions[row:row + 1].long(), lengths.index_select(0, request).long(),
                                visible[local:local + 1].long())),
            valid_pages=(pages >= 0) & (pages < cache.size(0)),
        )
        state = _STATE.setdefault(size, {})
        if row not in state:
            state[row] = ({name: torch.empty_like(value) for name, value in values.items()},
                          torch.zeros((), dtype=torch.int32, device=q.device), backend)
        buffers, hits, captured_backend = state[row]
        if backend != captured_backend or any(buffers[name].shape != value.shape for name, value in values.items()):
            raise ValueError("long selector changed backend or score geometry under the same packed shape")
        for name, value in values.items():
            buffers[name].copy_(value)
        hits.add_(1)


def finish(scope):
    if scope is None:
        return
    import torch

    size = scope["size"]
    state = _STATE.get(size, {})
    reports = {}
    for case, row in zip(scope["logical"], LAST_ROWS[size], strict=True):
        if row not in state or state[row][1].item() != 1:
            raise ValueError("long selector observation did not execute exactly once")
        buffers, _, backend = state[row]
        position, length, visible = buffers["geometry"].tolist()
        columns = buffers["scores"].numel()
        count = max(0, min(visible, columns))
        keys = buffers["key_bytes"][:count].contiguous().cpu().numpy()
        scores = buffers["scores"][:count].contiguous().cpu()
        score_bytes = scores.view(torch.uint8).reshape(count, scores.element_size()).numpy()
        reports[case] = dict(position=position, sequence_length=length, visible=visible, columns=columns,
                             backend=backend, invalid_visible_pages=int((~buffers["valid_pages"][:count]).sum()),
                             finite_visible_scores=int(scores.isfinite().sum()),
                             key_groups=[sha256(key.tobytes()).hexdigest() for key in keys],
                             score_groups=[sha256(score.tobytes()).hexdigest() for score in score_bytes])
    rank = torch.distributed.get_rank()
    with (ROOT / f"qsa-long-selector-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(dict(scope, selectors=reports)), file=out)
