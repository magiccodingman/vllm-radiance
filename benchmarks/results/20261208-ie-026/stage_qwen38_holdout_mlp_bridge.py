"""Extend the retained Qwen3.8 joint-GDN observer at the first open boundary."""

import argparse
from hashlib import sha256
from pathlib import Path

EXPECTED = "36886d7d48cd269a6792b0fe458a205eef95c1f62f0dfc65642a5f433f9f49fd"


def stage(payload):
    if sha256(payload).hexdigest() != EXPECTED:
        raise ValueError("Qwen3.8 held-out decoder observer source drift")
    source = payload.decode()
    start = "    embedded=fingerprints(inputs_embeds,indices)\n"
    target = "        with ExitStack() as stack:\n"
    output = '    path=Path(f"/ie026-capture/layers-rank{rank}.jsonl")\n'
    if any(source.count(anchor) != 1 for anchor in (start, target, output)):
        raise ValueError("Qwen3.8 decoder observer anchors changed")
    source = source.replace(start, '''    bridge = {}
    norm_capture = {}
    capture_norm = os.getenv("RADIANCE_IE026_HOLDOUT_NORM_CAPTURE") == "1"
    def bridge_hook(stage):
        def capture(value):
            if stage in bridge:
                raise ValueError(f"duplicate Qwen3.8 bridge tap: {stage}")
            bridge[stage] = fingerprints(value, indices)
        return capture
    def norm_before(module, args, kwargs):
        bridge_hook("post-attention-norm-input")((args, tuple(kwargs.values())))
        if not capture_norm:
            return
        positional = args + tuple(kwargs.values())
        if len(positional) != 2:
            raise ValueError("expected Qwen3.8 fused residual normalization arguments")
        hidden, residual = positional
        weight = module.weight
        rows = len(targets)
        if (type(module).__name__ != "GemmaRMSNorm" or rows not in (1, 4)
                or hidden.shape != residual.shape or hidden.shape[0] != rows
                or hidden.ndim != 2 or hidden.shape[1:] != weight.shape
                or any(v.dtype != torch.bfloat16 for v in (hidden, residual, weight))):
            raise ValueError("held-out post-attention normalization descriptor changed")
        norm_capture.update(hidden=hidden.detach().cpu().clone(),
                            residual=residual.detach().cpu().clone(),
                            weight=weight.detach().cpu().clone())
    def norm_after(module, _args, result):
        bridge_hook("post-attention-norm-output")(result)
        if not capture_norm:
            return
        normalized, added = result
        if any(v.dtype != torch.bfloat16 or v.shape != norm_capture["hidden"].shape
               for v in (normalized, added)):
            raise ValueError("held-out post-attention normalization output changed")
        norm_capture.update(normalized=normalized.detach().cpu().clone(),
                            added=added.detach().cpu().clone(), eps=float(module.variance_epsilon))
''' + start, 1)
    source = source.replace(target, target + '''            if step == 1:
                decoder = modules[1]
                norm = decoder.post_attention_layernorm
                stack.callback(norm.register_forward_pre_hook(norm_before, with_kwargs=True).remove)
                stack.callback(norm.register_forward_hook(norm_after).remove)
                before = bridge_hook("mlp-input")
                after = bridge_hook("mlp-output")
                stack.callback(decoder.mlp.register_forward_pre_hook(
                    lambda _mod, args, kwargs: before((args, tuple(kwargs.values()))),
                    with_kwargs=True,
                ).remove)
                stack.callback(decoder.mlp.register_forward_hook(
                    lambda _mod, _args, out: after(out),
                ).remove)
''', 1)
    source = source.replace(output, '''    if step == 1:
        expected = {"post-attention-norm-input", "post-attention-norm-output", "mlp-input", "mlp-output"}
        if set(bridge) != expected:
            raise ValueError("incomplete Qwen3.8 MLP bridge")
        if capture_norm:
            if set(norm_capture) != {"hidden", "residual", "weight", "normalized", "added", "eps"}:
                raise ValueError("incomplete held-out normalization tensor capture")
            role = "control" if row["positions"] == [12] else "mtp"
            eps = norm_capture.pop("eps")
            norm_path = Path(f"/ie026-capture/norm12-l1-rank{rank}.pt")
            fd = os.open(norm_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                torch.save(dict(rank=rank, role=role, packet=row["positions"], eps=eps,
                                operands=norm_capture), stream)
        bridge_path = Path(f"/ie026-capture/heldout-mlp-bridge-rank{rank}.json")
        fd = os.open(bridge_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(dict(rank=rank, step=step, positions=row["positions"], bridge=bridge), stream)
''' + output, 1)
    compile(source, "ie026_native_layers.py", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = stage(args.source.read_bytes())
    with args.output.open("x") as out:
        out.write(result)
