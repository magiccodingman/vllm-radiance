import hashlib
import json
from pathlib import Path

import early_producer_probe as probe
import torch

pool = torch.arange(60, dtype=torch.float32).reshape(10, 2, 3).transpose(-1, -2)
for packed, first in probe.FIRST.items():
    offsets = torch.tensor([0, first, packed], dtype=torch.int32)
    slots = torch.tensor([3, 7], dtype=torch.int32)
    initialized = torch.tensor([True, True])
    qkv = torch.arange(packed * 2, dtype=torch.float32).reshape(packed, 2)
    probe.conv_before(packed, qkv, pool, offsets, slots, initialized)
    probe.conv_after(packed, qkv + 1, fused=False)
    probe.report_conv(packed, 0)
    result = json.loads(Path("/width-layer-captures/gdn-conv-rank0.jsonl").read_text().splitlines()[-1])
    assert result["state_sha256"] == hashlib.sha256(pool[7].contiguous().numpy().tobytes()).hexdigest()
    assert result["materialized_post_conv"] and len(result["input_hashes"]) == 1424
    stored = probe.FULL_STAGES[packed, (2, "actual-post-conv")]
    assert torch.equal(probe.read_owned(stored, packed), qkv[first:] + 1)

invalid = torch.tensor([3, 12], dtype=torch.int32)
probe.conv_before(packed, qkv, pool, offsets, invalid, initialized)
probe.conv_after(packed, qkv, fused=True)
try:
    probe.report_conv(packed, 0)
except ValueError as exc:
    assert "out of range" in str(exc) or "in range" in str(exc)
else:
    raise AssertionError("out-of-range convolution state was accepted")
print("Convolution capture CPU controls passed for strided state, both placements and invalid slot")
