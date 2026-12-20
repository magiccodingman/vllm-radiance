"""Offline diagnostic mount only. Perturb an already rejected draft suffix."""
from pathlib import Path
import json
import os


def install():
    from peer_head import install as patch
    patch(Path("runner.orig"), taps=True)
    path = Path("model_runner.py")
    text = path.read_text()
    point = "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens"
    if text.count(point) != 1:
        raise ValueError("draft dispatch changed")
    text = text.replace(point, """            from .discard import control
            control(input_batch, draft_tokens, num_spec_tokens)
""" + point)
    compile(text, "model_runner.py", "exec")
    path.write_text(text)


def control(batch, tokens, width):
    from .peer_head import ROOT, CALLS
    marker = ROOT / "enabled"
    if not marker.is_file():
        return
    mode = marker.read_text().strip()
    if CALLS.get(mode) != 2:
        return
    import torch
    rank = torch.distributed.get_rank()
    out = ROOT / f"proposal-{mode}-{rank}.json"
    if out.exists():
        return
    solo = mode == "peeronly"
    count = 1 if solo else 2
    if width != 3 or tuple(tokens.shape) != (count, 3):
        return
    before = tokens.tolist()
    old, new = (1220, 1902) if solo else (1902, 1220)
    if before[-1] != [3274, old, 460]:
        return
    # First rejected proposal stays unchanged. No target or accepted IDs written.
    if (ROOT / "exchange").exists():
        tokens[-1, 1] = new
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(dict(rank=rank, mode=mode, before=before, after=tokens.tolist()), stream)


if __name__ == "__main__":
    install()
