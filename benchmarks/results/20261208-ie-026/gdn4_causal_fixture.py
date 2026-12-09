"""Diagnostic-only checkpoint reference for authentic layer-4 QKVZ rows."""
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path

import torch
from vllm.radiance_qsa_backend import _SCOPE, live_graph_boundary

ROOT = Path("/width-layer-captures")
FIRST = {2718: 1294, 2725: 1301}
CAP = 5 * 1024**2


@lru_cache(maxsize=1)
def load_oracle():
    expected = Path("/ie026-gdn4-oracle.sha").read_text().strip()
    with Path("/ie026-gdn4-oracle.pt").open("rb") as stream:
        data = stream.read(CAP + 1)
    if len(data) > CAP or sha256(data).hexdigest() != expected:
        raise ValueError("QKVZ causal oracle failed authentication")
    return torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")


def require_words(actual, expected, label):
    if (actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16
            or actual.shape != expected.shape
            or not torch.equal(actual.view(torch.int16), expected.view(torch.int16))):
        raise ValueError(f"QKVZ causal {label} does not match the sealed evidence")


@live_graph_boundary
def replace_gdn4_qkvz(inputs, output, weight):
    scope = _SCOPE.get()
    if scope is None:
        return
    _, focal, packed, _ = scope
    mode = (ROOT / "gdn4-mode.txt").read_text().strip()
    if mode not in ("disabled", "noop", "canonical"):
        raise ValueError("invalid QKVZ causal control")
    first = FIRST.get(packed)
    if (first is None or focal.start != first or focal.stop != first + 1424
            or torch.cuda.is_current_stream_capturing() or inputs.shape != (packed, 2048)
            or output.shape != (packed, 6144) or not output.is_contiguous()):
        raise ValueError("QKVZ causal descriptor or owner mismatch")
    rank = torch.distributed.get_rank()
    fixture = load_oracle()[rank]
    if (weight.dtype != torch.bfloat16 or weight.shape != (6144,2048)
            or sha256(weight.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest()
            != fixture["weight_sha256"]):
        raise ValueError("layer-4 QKVZ loaded weight differs from the certified shard")
    offsets = fixture["offsets"]
    if not 0 < len(offsets) <= 64 or offsets != sorted(set(offsets)) or not 0 <= offsets[0] <= offsets[-1] < 1424:
        raise ValueError("QKVZ causal row indices failed admission")
    indices = torch.tensor([first+i for i in offsets], device=output.device)
    stock = output.index_select(0, indices).cpu()
    require_words(inputs.index_select(0, indices).cpu(), fixture["input"], "input")
    require_words(stock, fixture["stock"][packed], "stock output")
    selected = fixture["canonical"] if mode == "canonical" else stock
    if mode != "disabled":
        output.index_copy_(0, indices, selected.to(device=output.device))
    with (ROOT / f"gdn4-causal-rank{rank}.jsonl").open("a") as stream:
        print(json.dumps(dict(rank=rank, packed=packed, mode=mode, rows=len(offsets),
                              output_sha256=sha256(selected.view(torch.uint8).numpy()).hexdigest())),
              file=stream)
