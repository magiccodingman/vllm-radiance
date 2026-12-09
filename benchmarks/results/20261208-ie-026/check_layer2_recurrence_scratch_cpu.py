import early_producer_probe as probe
import torch

probe.CAP_BYTES = 64
a = torch.arange(8, dtype=torch.int32)
left = probe.reserve_buffers("recurrent", {"q": a})["q"]
right = probe.reserve_buffers("recurrent", {"q": a.clone()})["q"]
assert left is right
left["value"].copy_(a)
left["placement"].fill_(2718)
assert torch.equal(probe.read_owned(left, 2718), a)
right["placement"].fill_(2725)
try:
    probe.read_owned(left, 2718)
except ValueError as exc:
    assert "overwritten" in str(exc)
else:
    raise AssertionError("stale placement accepted")
try:
    probe.reserve_buffers("recurrent", {"k": a})
except ValueError as exc:
    assert "allocation exceeds cap" in str(exc)
else:
    raise AssertionError("over-cap allocation accepted")
assert len(probe.SHARED) == 1
print("Shared scratch passed reuse, stale placement and preallocation-cap controls")

from types import SimpleNamespace
import hashlib
import json
from pathlib import Path

probe.SHARED.clear()
probe.CAP_BYTES = 128 * 1024**2
assert not probe.RECURRENCE
for packed, first in probe.FIRST.items():
    boundary = first + 1424
    # Nine peer spans model the large metadata batch that defeated the first guard.
    offsets = [0, *range(1, 9), first, boundary]
    state = torch.arange((len(offsets) - 1) * 6, dtype=torch.float32).reshape(-1, 2, 3)
    metadata = SimpleNamespace(
        num_actual_tokens=packed,
        prefill_query_start_loc=torch.tensor(offsets, dtype=torch.int32),
        prefill_state_indices=torch.arange(start=1, end=len(offsets), dtype=torch.int32),
        prefill_has_initial_state=torch.ones(len(offsets) - 1, dtype=torch.bool),
        num_decode_tokens=0,
        spec_sequence_masks=None,
    )
    q = torch.arange(packed * 2, dtype=torch.float32).reshape(1, packed, 2)
    probe.record_recurrence("language.layers.2.linear_attn", "chunk", metadata, q, q, q, q, q, state)
    probe.report_recurrence(packed, 0)
    result = json.loads(Path("/width-layer-captures/gdn-recurrence-rank0.jsonl").read_text().splitlines()[-1])
    assert result["initial_state_sha256"] == hashlib.sha256(state[-1].numpy().tobytes()).hexdigest()
    assert result["focal_index"] == len(offsets) - 2
    assert all(len(rows) == 1424 for rows in result["row_hashes"].values())
assert len(probe.SHARED) == 9
probe.reset(2725)
metadata.prefill_query_start_loc[-2] -= 1
probe.record_recurrence("language.layers.2.linear_attn", "chunk", metadata, q, q, q, q, q, state)
try:
    probe.report_recurrence(2725, 0)
except ValueError as exc:
    assert "does not bind" in str(exc)
else:
    raise AssertionError("wrong focal position accepted")
print("Native state observer CPU controls passed across both placement shapes")
