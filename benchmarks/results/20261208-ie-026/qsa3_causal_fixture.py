"""Apply a private direct-rounding fixture only inside the bound layer-3 QSA scope."""
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path

import torch

from qsa_exact_operation_panel import digest, row_digest

ROOT = Path("/width-layer-captures")
FIRST_ROW = {2718: 1294, 2725: 1301}


@lru_cache(maxsize=1)
def load():
    with Path("/ie026-qsa3-oracle.pt").open("rb") as stream:
        raw = stream.read(1024**2 + 1)
    expected = Path("/ie026-qsa3-oracle.sha").read_text().strip()
    if len(raw) > 1024**2 or sha256(raw).hexdigest() != expected:
        raise ValueError("layer-3 QSA oracle failed authentication")
    manifest = json.loads(Path("/ie026-qsa3-manifest.json").read_text())
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True), manifest


def require_equal(actual, expected, label):
    if (actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16
            or actual.shape != expected.shape
            or not torch.equal(actual.view(torch.int16), expected.view(torch.int16))):
        raise ValueError(f"layer-3 QSA fixture failed {label} admission")


def apply_reference(focal, packed, rank, measured, weight_hash, hidden, raw_q, raw_k):
    first = FIRST_ROW.get(packed)
    mode = (ROOT / "qsa3-mode.txt").read_text().strip()
    if (first is None or focal.start != first or focal.stop != first + 1424
            or mode not in ("disabled", "noop", "canonical")):
        raise ValueError("unsupported layer-3 QSA causal scope")
    data, certificate = load()
    manifest = certificate["manifest"]
    frame = manifest["ranks"][str(rank)][str(packed)]
    if weight_hash != manifest["weight"] or measured != frame["rows"]:
        raise ValueError("layer-3 QSA full focal seals differ from certificate")
    fixture = data[rank]
    offsets = fixture["offsets"]
    if len(offsets) != 9 or offsets != sorted(set(offsets)) or not 0 <= offsets[0] <= offsets[-1] < 1424:
        raise ValueError("invalid layer-3 QSA affected rows")
    indices = torch.tensor([first + offset for offset in offsets], device=hidden.device)
    stock = torch.cat((raw_q.index_select(0, indices).cpu(), raw_k.index_select(0, indices).cpu()), dim=1)
    require_equal(hidden.index_select(0, indices).cpu(), fixture["common_input"], "inputs")
    require_equal(stock, fixture["stock"][packed], "stock outputs")
    selected = fixture["canonical"] if mode == "canonical" else stock
    if mode != "disabled":
        replacement = selected.to(hidden.device)
        raw_q.index_copy_(0, indices, replacement[:, :512])
        raw_k.index_copy_(0, indices, replacement[:, 512:])
    whole = {"q": row_digest(raw_q[focal]), "k": row_digest(raw_k[focal])}
    with (ROOT / f"qsa3-causal-rank{rank}.jsonl").open("a") as stream:
        print(json.dumps(dict(mode=mode, packed=packed, rank=rank, rows=len(offsets),
                              selected_sha256=digest(selected), full_focal=whole)), file=stream)
