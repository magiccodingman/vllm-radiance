"""IE-027-A02. Diagnostic-only extension of IE026's pre-sampler capture."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

PIN = "4e02d7eb458e25a707f814b86cc069b6c38080dad7f6274bab8bfb1e1114d3f6"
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
    if mode not in ("scores-solo","scores-medium","scores-medium2","scores-solo2"):
        raise ValueError("unexpected trace mode")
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
    owners = list(map(int, batch.prefill_len_np[:len(ids)]))
    if len(set(owners)) != len(owners) or not set(owners).issubset({79,111}):
        raise ValueError("unexpected prompt lengths")
    if 79 not in owners:
        return
    i = owners.index(79)
    if int(batch.seq_lens_cpu_upper_bound[i]) < 434:
        return
    lo, hi = offsets[i:i + 2]
    if not 1 <= hi - lo <= 4:
        raise ValueError("unexpected verification width")
    call = CALLS.get(mode, 0)
    CALLS[mode] = call + 1
    for j in range(lo, hi):
        index = int(batch.logits_indices[j])
        pos = int(batch.positions[index])
        if not (434 <= pos <= 447 or 481 <= pos <= 485):
            continue
        record = dict(mode=mode, rank=rank, call=call, position=pos, row=j,
                      rows=rows, owners=owners, offsets=offsets,
                      consumed=int(batch.input_ids[index]))
        if 436 <= pos <= 443:
            from vllm.models.qwen4_exp.amd.model import _landmarks
            bounds = batch.query_start_loc_np
            check_slot(index, bounds, i, len(ids), _landmarks, pos)
            record["token_index"] = index
            record["bounds"] = list(map(int, bounds[:len(ids)+1]))
            record["sites"]={}
            for k,v in _landmarks.items():
                v._stamp[index].fill_(-1)
                data=v._marks[:,index].detach().contiguous().cpu().view(torch.uint8).numpy()
                record["sites"][k]=[sha256(x.tobytes()).hexdigest() for x in data]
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
        if pos == 484:
            record["scores"] = [float(logits[j, tid]) for tid in (11, 1892)]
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
    install(Path(sys.argv[1]), taps=True)

def check_slot(index, bounds, owner, count, sites, pos):
    if not (0 <= owner < count and len(bounds) > count and bounds[0] == 0
            and all(a <= b for a,b in zip(bounds[:count],bounds[1:count+1]))
            and 0 <= index < 8 and bounds[owner] <= index < bounds[owner+1]):
        raise ValueError("padding or wrong owner")
    if set(sites) != {0,1,2,3,5,7,11,15,19} or any(int(v._stamp[index]) != pos for v in sites.values()):
        raise ValueError("missing or stale landmark")
