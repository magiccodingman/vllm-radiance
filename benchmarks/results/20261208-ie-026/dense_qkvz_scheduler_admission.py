"""Record a nonce-bound scheduler commit before releasing the preconnected focal client."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

from dense_qkvz_peer_admission import ARM, SIGNAL

PEER = "723cf8fa60d83b080839e41a413e464c6d1324098229a35951e4cfe6b04c8cff"


def publish(path, record):
    temporary = path.with_suffix(".pending")
    with temporary.open("x") as out:
        json.dump(record, out)
    os.link(temporary, path)
    temporary.unlink()


def prompt_digest(token_ids):
    if token_ids is None or len(token_ids) != 128:
        raise ValueError("expected exactly 128 peer token IDs")
    ids = list(token_ids)
    if len(ids) != 128 or any(type(x) is not int or not 0 <= x < 2**31 for x in ids):
        raise ValueError("invalid peer token ID")
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def signal_commit(root, output):
    if not (root / ARM).exists() or (root / SIGNAL).exists() or not output.num_scheduled_tokens:
        return
    nonce = (root / ARM).read_text()
    (request,) = output.scheduled_new_reqs
    digest = prompt_digest(request.prompt_token_ids)
    if (not re.fullmatch("[a-f0-9]{32}", nonce) or
            not re.fullmatch(f"cmpl-ie026-a11-mixed-peer-{nonce}-0-[0-9a-f]{{8}}", request.req_id)
            or output.num_scheduled_tokens != {request.req_id: 128}
            or output.scheduled_cached_reqs.req_ids or output.scheduled_spec_decode_tokens
            or request.num_computed_tokens != 0 or digest != PEER):
        raise ValueError("scheduler commit did not match the original peer-only prefill")
    publish(root / SIGNAL, dict(salt=nonce, rows=128, rank=None, stage="scheduler-commit",
                               peer_prompt_sha256=digest, monotonic_ns=time.monotonic_ns()))


def observe_pack(positions, ids):
    root = Path("/radiance-observer")
    if positions.shape[-1] != 2168 or not (root / ARM).exists():
        return
    import torch
    rank = torch.distributed.get_rank()
    axes = positions.reshape(-1, 2168)[:, :4].detach().cpu().tolist()
    publish(root / f"dense-mixed-peer-rank-{rank}.json", dict(rank=rank, rows=2168,
            peer_positions=axes, peer_ids=ids.reshape(-1)[:4].detach().cpu().tolist()))
