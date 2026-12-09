"""Narrow eager Qwen4 worker adapter for native sampling and draft scheduling."""

from collections.abc import Mapping
from dataclasses import dataclass
import re

from .diagnostic_contract import DiagnosticError
from .forced_history import ForcedHistory, force_sampler_logits, forced_draft_row


def diagnostic_request_key(request: str):
    # OpenAI completions append a prompt index and the engine adds an ID suffix.
    match = re.fullmatch(r"cmpl-ie004-([a-f0-9]{16})-0-[a-f0-9]{8}", request)
    if match:
        return match[1]
    if "ie004-" in request:
        raise DiagnosticError("unrecognized forced-history request identity")
    return None


@dataclass(frozen=True)
class NativeRows:
    request_ids: tuple[str, ...]
    offsets: tuple[int, ...]
    positions: tuple[int, ...]
    consumed: tuple[int, ...]

    def spans(self):
        if (
            len(self.offsets) != len(self.request_ids) + 1
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.positions)
            or len(self.positions) != len(self.consumed)
            or self.offsets != tuple(sorted(self.offsets))
            or len(set(self.request_ids)) != len(self.request_ids)
        ):
            raise DiagnosticError("native sampler offsets or request ownership are invalid")
        return zip(self.request_ids, self.offsets[:-1], self.offsets[1:], strict=True)


def apply_native_history(logits, rows: NativeRows, histories: Mapping[str, ForcedHistory]):
    active = []
    selected = {}
    for request, start, end in rows.spans():
        history = histories.get(request)
        if history is not None:
            boundary = len(history.prefix) - 1
            while start < end and rows.positions[start] < boundary:
                if history.prefix[rows.positions[start]] != rows.consumed[start]:
                    raise DiagnosticError("native prefill consumed a different history token")
                start += 1
            if start < end:
                selected[request] = history
        if start < end:
            active.append((request, start, end))
    if not selected:
        return 0
    return force_sampler_logits(logits, rows.positions, rows.consumed, active, selected)


def replace_native_drafts(drafts, rows: NativeRows, histories, sampled, counts, vocabulary_size):
    import torch

    updates = []
    for index, (request, start, end) in enumerate(rows.spans()):
        if request not in histories:
            continue
        count = int(counts[index])
        if not 0 <= count <= end - start or count > sampled.shape[1]:
            raise DiagnosticError("committed token count is outside the native row span")
        tokens = sampled[index, :count].tolist()
        replacement = forced_draft_row(
            histories[request], rows.positions[start] if count else 0,
            rows.consumed[start] if count else 0, tokens,
            drafts.shape[1], vocabulary_size,
        )
        updates.append((index, replacement))
    for index, replacement in updates:
        drafts[index].copy_(torch.as_tensor(replacement, dtype=drafts.dtype, device=drafts.device))
    return len(updates)


def diagnostic_batch(input_batch, directory):
    """Read a sealed, request-specific history only for the diagnostic route."""
    from pathlib import Path

    from .diagnostic_contract import authenticate, private_json

    tagged = {}
    for request in input_batch.req_ids:
        key = diagnostic_request_key(request)
        if key is not None:
            plan = private_json(Path(directory) / (key + ".json"))
            authenticate(plan)
            tagged[request] = ForcedHistory(tuple(plan["prefix"]), tuple(plan["suffix"]))
    if not tagged:
        return None
    slots = input_batch.logits_indices
    rows = NativeRows(tuple(input_batch.req_ids), tuple(input_batch.cu_num_logits_np.tolist()),
                      tuple(input_batch.positions[slots].tolist()),
                      tuple(input_batch.input_ids[slots].tolist()))
    return rows, tagged


def capture_raw_logits(logits, rows, histories, destination):
    """Record unmasked post-reduction logits for the tagged token history."""
    import hashlib
    import json
    from pathlib import Path
    import torch

    if torch.distributed.get_rank() != 0:
        return
    with Path(destination).open("a") as stream:
        for request, start, end in rows.spans():
            if request not in histories or start == end:
                continue
            matrix = logits[start:end].detach().cpu().contiguous()
            for index, value in enumerate(matrix):
                row = start + index
                raw = value.view(torch.uint8).numpy().tobytes()
                print(json.dumps({
                    "request": request, "history_sha256": histories[request].sha256,
                    "position": rows.positions[row], "consumed": rows.consumed[row],
                    "native_rows_for_request": end - start,
                    "dtype": str(value.dtype), "sha256": hashlib.sha256(raw).hexdigest(),
                }), file=stream)


def native_logit_observations(records, history: ForcedHistory, committed_count: int):
    """Validate complete committed post-reduction coverage before comparison."""
    from .diagnostic_contract import Boundary, Observation, integer

    integer(committed_count, minimum=1)
    if committed_count > len(history.suffix):
        raise DiagnosticError("commit exceeds the forced history")
    start = len(history.prefix) - 1
    expected = set(range(start, start + committed_count))
    observed = {}
    for row in records:
        if row["history_sha256"] != history.sha256:
            raise DiagnosticError("raw logit row belongs to a different forced history")
        pos = integer(row["position"])
        if pos not in expected:
            continue
        if pos in observed:
            raise DiagnosticError("multiple raw logit rows for one committed token position")
        history.decision(pos, row["consumed"], max(history.suffix) + 1)
        observation = Observation(pos, Boundary(0, "post-reduction-logits"), row["sha256"])
        observation.document()
        observed[pos] = observation
    if observed.keys() != expected:
        raise DiagnosticError("incomplete raw logit coverage over committed positions")
    return [observed[pos] for pos in sorted(expected)]
