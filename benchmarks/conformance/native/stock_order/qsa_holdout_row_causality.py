"""One-row diagnostic substitution for the independent PIECEWISE witness."""
from hashlib import sha256
import json
import os
from pathlib import Path

from qsa_prefill_owner_audit import ROOT


CONTEXT = Path(__file__).parent
MODE = os.getenv("RADIANCE_QSA_ROW_CAUSAL", "")
PACKED, WIDTH = 2853, 2048
POSITION, PHYSICAL = 12095, 1215
_STATE = None


def buffers(device):
    import torch

    global _STATE
    if _STATE is None:
        _STATE = (
            torch.empty(WIDTH, dtype=torch.bfloat16, device=device),
            torch.empty(WIDTH, dtype=torch.bfloat16, device=device),
            torch.empty(WIDTH, dtype=torch.bfloat16, device=device),
            torch.zeros((), dtype=torch.bool, device=device),
            torch.zeros((), dtype=torch.int32, device=device),
        )
    return _STATE


def begin(scope, device):
    if scope is None:
        return
    import torch

    if (MODE not in {"stock", "noop", "restore"} or scope["mode"] != "PIECEWISE"
            or scope["size"] != PACKED or scope["logical"][0] != "timestamp"
            or scope["positions"] != [12303, 12308]):
        raise ValueError("row replay does not own the exact later-peer placement")
    original, realized, replacement, active, hits = buffers(device)
    original.zero_()
    realized.zero_()
    active.fill_(MODE == "restore")
    hits.zero_()
    if MODE != "stock":
        rank = torch.distributed.get_rank()
        evidence = json.loads((CONTEXT / "qsa-row-causal-seal.json").read_text())[str(rank)]
        payload = (CONTEXT / f"qsa-row-stock-rank{rank}.raw").read_bytes()
        if len(payload) != WIDTH * 2 or sha256(payload).hexdigest() != evidence["stock"]:
            raise ValueError("retained row fails the independent stock fingerprint")
        replacement.copy_(torch.frombuffer(bytearray(payload), dtype=torch.bfloat16))


def apply(value):
    if value.shape[0] != PACKED:
        return value
    import torch

    if value.shape != (PACKED, WIDTH) or value.dtype != torch.bfloat16:
        raise ValueError("projected QSA row descriptor changed")
    original, realized, replacement, active, hits = buffers(value.device)
    original.copy_(value[PHYSICAL])
    realized.copy_(torch.where(active, replacement, value[PHYSICAL]))
    result = value.clone()
    result[PHYSICAL].copy_(realized)
    hits.add_(1)
    return result


def finish(scope):
    if scope is None:
        return
    import torch

    rank = torch.distributed.get_rank()
    original, realized, _, active, hits = _STATE
    active.zero_()
    if hits.item() != 1:
        raise ValueError("projected row replacement did not run once inside the selected forward")
    original_payload, realized_payload = [x.detach().view(torch.uint8).cpu().numpy().tobytes()
                                          for x in (original, realized)]
    before, after = [sha256(payload).hexdigest() for payload in (original_payload, realized_payload)]
    seal = json.loads((CONTEXT / "qsa-row-causal-seal.json").read_text())[str(rank)]
    expected_before = seal["stock"] if MODE == "stock" else seal["canonical"]
    expected_after = seal["stock"] if MODE == "restore" else expected_before
    if (before, after) != (expected_before, expected_after):
        raise ValueError("projected row failed the frozen before/after fingerprints")
    if MODE == "stock":
        file = ROOT / f"qsa-row-stock-rank{rank}.raw"
        descriptor = os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as out:
            out.write(original_payload)
    with (ROOT / f"qsa-row-causal-rank{rank}.jsonl").open("x") as out:
        json.dump(dict(mode=MODE, position=POSITION, physical=PHYSICAL, owner=scope["owner"],
                       original=before, realized=after, hits=1), out)
