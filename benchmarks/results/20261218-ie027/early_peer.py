"""Eager-only peer diagnostic. Four landmarks on one verification call."""
from pathlib import Path
from hashlib import sha256
import json
import os


def install(gap=False):
    data = Path("model.orig").read_bytes()
    if sha256(data).hexdigest() != "2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02":
        raise ValueError("AMD decoder changed")
    src = data.decode()
    for point, site, args in [
        ("        attn_hc = self.attn_hyper_connection", "entry", "hidden_states, prev_block_output, prev_injection"),
        ("        if aux_taps is not None:", "input", "block_input, injection"),
        ("        mlp_hc = self.mlp_hyper_connection", "attention", "attn_out"),
        ("        if self.use_sequence_parallel:\n            # MoE consumes", "mixed", "block_input, injection"),
        ("        return hidden_states, mlp_out, injection", "experts", "mlp_out"),
    ]:
        if src.count(point) != 1:
            raise ValueError(point)
        src = src.replace(point, f'''        if self.layer_idx in (0, 3, 7, 15):
            from .early_peer import capture
            capture(self.layer_idx, "{site}", positions, {args})
''' + point)
    if gap:
        src = src.replace("if self.layer_idx in (0, 3, 7, 15):", "if self.layer_idx in (4, 5, 6):")
        marker = '            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),\n        )'
        if src.count(marker) != 1:
            raise ValueError("constructor changed")
        src = src.replace(marker, marker + """
        if self.layer_idx in (4, 5, 6):
            from .early_peer import register
            register(self)
""")
    compile(src, "model.py", "exec")
    Path("model.py").write_text(src)


def register(block):
    def add(module, name):
        def tap(_, args, output):
            y = output[0] if isinstance(output, tuple) else output
            if isinstance(y, torch.Tensor) and args and isinstance(args[0], torch.Tensor):
                capture(block.layer_idx, name, None, args[0], y)
        if module is not None:
            module.register_forward_hook(tap)

    import torch
    if hasattr(block, "linear_attn"):
        for name in ("in_proj_qkvz", "in_proj_ba", "norm", "out_proj"):
            add(getattr(block.linear_attn, name, None), name)
    add(block.mlp.gate, "router")
    add(block.mlp.shared_expert, "shared")


def capture(layer, site, positions, *features):
    from vllm.v1.worker.gpu.peer_head import CALLS, ROOT
    marker = ROOT / "enabled"
    if not marker.is_file():
        return
    mode = marker.read_text().strip()
    if CALLS.get(mode) != 3:
        return
    import torch
    rank = torch.distributed.get_rank()
    n = 4 if mode == "peeronly" else 8
    if positions is not None:
        pos = positions.reshape(-1, positions.shape[-1])[0]
        if len(pos) != n or pos[-4:].tolist() != [13, 14, 15, 16]:
            return
    values = []
    for x in features:
        if x is None:
            values.append(None)
            continue
        if len(x) != n or x[0].numel() > 16384:
            return
        values.append([sha256(row.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                       for row in x[-4:-2]])
    path = ROOT / f"early-{mode}-{rank}.jsonl"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as out:
        print(json.dumps([layer, site, values]), file=out)


if __name__ == "__main__":
    install()
