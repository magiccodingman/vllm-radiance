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
    def bridge_hook(stage):
        def capture(value):
            if stage in bridge:
                raise ValueError(f"duplicate Qwen3.8 bridge tap: {stage}")
            bridge[stage] = fingerprints(value, indices)
        return capture
''' + start, 1)
    source = source.replace(target, target + '''            if step == 1:
                decoder = modules[1]
                for name, module in (("post-attention-norm", decoder.post_attention_layernorm),
                                     ("mlp", decoder.mlp)):
                    before = bridge_hook(f"{name}-input")
                    after = bridge_hook(f"{name}-output")
                    stack.callback(module.register_forward_pre_hook(
                        lambda _mod, args, kwargs, tap=before: tap((args, tuple(kwargs.values()))),
                        with_kwargs=True,
                    ).remove)
                    stack.callback(module.register_forward_hook(
                        lambda _mod, _args, out, tap=after: tap(out),
                    ).remove)
''', 1)
    source = source.replace(output, '''    if step == 1:
        expected = {"post-attention-norm-input", "post-attention-norm-output", "mlp-input", "mlp-output"}
        if set(bridge) != expected:
            raise ValueError("incomplete Qwen3.8 MLP bridge")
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
