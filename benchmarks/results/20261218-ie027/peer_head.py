"""IE-027-A02. Diagnostic-only extension of IE026's pre-sampler capture."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

PIN = "b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57"
ROOT = Path("/ie027-trace")
CALLS = {}
FLIP = os.getenv("IE027_PEER_FLIP") == "1"


def install(path, taps=False):
    data = path.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected runner")
    anchor = "        if self.masked_token_ids is not None:"
    text = data.decode()
    if text.count(anchor) != 1:
        raise ValueError("unexpected sampling boundary")
    text = text.replace(anchor, """        from .peer_head import observe
        observe(input_batch, logits, sample_hidden_states, shard_metadata is not None)
""" + anchor)
    if taps:
        sig = "        grammar_output: GrammarOutput | None,\n    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:"
        call = "            hidden_states, input_batch, grammar_output\n        )"
        if text.count(sig) != 1 or text.count(call) != 1:
            raise ValueError("unexpected aux boundary")
        text = text.replace(sig, sig.replace("None,", "None,\n        peer_aux=None,"))
        text = text.replace(call, call.replace("grammar_output", "grammar_output, peer_aux=aux_hidden_states"))
        text = text.replace("sample_hidden_states, shard_metadata is not None)",
                            "sample_hidden_states, shard_metadata is not None, peer_aux)")
    compile(text, "model_runner.py", "exec")
    path.with_name("model_runner.py").write_text(text)


def trailing_solo(mode, owners, calls):
    # Only the prior, already captured request may drain across the marker.
    return (mode == "second" and owners == ["peer-0"]
            and calls.get("peeronly", 0) >= 8 and not calls.get("second", 0))


def observe(batch, logits, hidden, sharded, aux=None):
    marker = ROOT / "enabled"
    if not marker.is_file():
        return
    mode = marker.read_text().strip()
    if mode not in ("peeronly", "second") or CALLS.get(mode, 0) >= (17 if FLIP else 3):
        return
    import torch
    rank = torch.distributed.get_rank()
    ids = list(batch.req_ids)
    offsets = list(map(int, batch.cu_num_logits_np))
    rows = len(batch.logits_indices)
    if (sharded or torch.distributed.get_world_size() != 2 or not 1 <= rows <= 8
            or hidden.shape != (rows, 2048) or logits.ndim != 2 or len(logits) != rows
            or not 1 <= logits.shape[1] <= 250000 or len(ids) != len(offsets) - 1
            or offsets[0] != 0 or offsets[-1] != rows):
        raise ValueError("unqualified geometry")
    expected = ["peer-0"] if mode == "peeronly" else ["ordered-0", "ordered-1"]
    owners = []
    for request in ids:
        match = re.fullmatch(r"cmpl-ie026-a11-mixed-(peer-0|ordered-[01])(?:-[0-9a-f]{8})?", request)
        if not match:
            raise ValueError("unexpected owner")
        owners.append(match[1])
    if FLIP and trailing_solo(mode, owners, CALLS):
        return
    if not set(owners).issubset(expected) or len(set(owners)) != len(owners):
        raise ValueError("unexpected peers")
    # The engine can schedule either request alone. Never attribute
    # another request's rows to the peer or infer placement from API order.
    if expected[-1] not in owners:
        return
    i = owners.index(expected[-1])
    lo, hi = offsets[i:i + 2]
    if not 1 <= hi - lo <= 4:
        raise ValueError("unexpected verification width")
    call = CALLS.get(mode, 0)
    CALLS[mode] = call + 1
    for j in range(lo, hi):
        index = int(batch.logits_indices[j])
        pos = int(batch.positions[index])
        if not 10 <= pos <= (26 if FLIP else 12):
            continue
        record = dict(mode=mode, rank=rank, call=call, position=pos, row=j,
                      rows=rows, owners=owners, offsets=offsets,
                      consumed=int(batch.input_ids[index]))
        if aux is not None:
            if not 1 <= len(aux) <= 12:
                raise ValueError("unexpected taps")
            record["taps"] = []
            for feature in [*aux, hidden]:
                value = feature[j if feature is hidden else index]
                if value.shape != (2048,) or value.dtype != torch.bfloat16:
                    raise ValueError("unexpected tap shape")
                data = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                record["taps"].append(sha256(data).hexdigest())
        if FLIP and pos == 26:
            record["scores"] = [float(logits[j, tid]) for tid in (4752, 803)]
        for name, value in (("head", hidden[j]), ("logits", logits[j])):
            if FLIP and pos != 26:
                continue
            data = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            if len(data) > 1024**2:
                raise ValueError("row exceeds byte cap")
            if FLIP and name == "head":
                path = ROOT / f"{mode}-{rank}-{call}-{j}.bf16"
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as out:
                    out.write(data)
            record[name] = dict(dtype=str(value.dtype), words=value.numel(),
                                sha256=sha256(data).hexdigest())
        fd = os.open(ROOT / f"rank{rank}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a") as out:
            print(json.dumps(record), file=out)


if __name__ == "__main__":
    import sys
    install(Path(sys.argv[1]))
