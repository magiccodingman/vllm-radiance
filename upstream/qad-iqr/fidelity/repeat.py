"""Compare identical inputs across repeated Glimmer decoder calls and processes."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from floor import (
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    Source,
)
from hidden import batches, forward_layer
from score import panel

from candidate import Candidate
from device_bound import bound
from fast_decode import read


def digest(x):
    return hashlib.sha256(
        x.detach().contiguous().view(torch.uint8).cpu().numpy()
    ).hexdigest()


@torch.inference_mode()
def run(tag):
    bound()
    src = Source("INT4")
    docs, _, raw = panel("screen")
    groups = batches(docs, raw, "cuda")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    c = Candidate("INT4", "/old/IQ3R-plus.rad")
    emb = c.vocab("token_embd.weight").cuda()
    # Preserve all screen shapes and vary the second allocation's address.
    current = [model.embed_tokens.embed_norm(emb[x]) for x, _ in groups]
    if tag.startswith("trace"):
        print("emb", digest(emb[:256]), "rope", digest(rope.inv_freq))
    del emb
    print("groups", [tuple(x.shape) for x in current], flush=True)
    if tag == "tracecpu_sdpa" or "sample" in tag:

        def capture(module, inputs, out):
            if "sample" in tag:
                print(
                    "projection", digest(inputs[0])[:16], digest(out)[:16], flush=True
                )
            path = Path("scratch/layer0-output.pt")
            if not path.exists():
                with path.open("xb") as f:
                    torch.save((inputs[0], module.weight.detach(), out), f)

        model.layers[0].self_attn.o_proj.register_forward_hook(capture)
    with Path("evaluation", tag + ".jsonl").open("x") as log:
        for i, layer in enumerate(model.layers):
            args = (
                cfg.layer_rope_theta[i],
                cfg.sliding_window
                if cfg.layer_types[i] == "sliding_attention"
                else None,
                rope,
                1024,
            )
            params = {}
            for k, d in c.plan.items():
                if not k.startswith(f"blk.{i}."):
                    continue
                v = c.read(k).cuda() if tag.startswith("tracecpu") else read(c, k)
                if tag.startswith("trace"):
                    print("weight", k, digest(v), flush=True)
                parts = d["pieces"]
                for p, w in zip(
                    parts, v.split([p["shape"][0] for p in parts]), strict=True
                ):
                    params[p["tensor"].split(f"layers.{i}.")[1]] = w
            layer.load_state_dict(params, strict=True, assign=True)
            xs = []
            for j, x in enumerate(current):
                y = forward_layer(layer, x, *args)
                z = forward_layer(layer, x, *args)
                detail = {
                    "layer": i,
                    "group": j,
                    "output": digest(y),
                    "changed": int((y != z).sum()),
                }
                if detail["changed"] or tag.startswith("trace"):
                    detail.update(input=digest(x), ops=[])
                    saved = []
                    module_names = {v: k for k, v in layer.named_modules()}

                    def observe(
                        m,
                        a,
                        out,
                        saved=saved,
                        names=module_names,
                    ):
                        t = out[0] if isinstance(out, tuple) else out
                        saved.append((names[m], digest(t)))

                    modules = [
                        (k, m)
                        for k, m in layer.named_modules()
                        if not list(m.children()) or k in ("self_attn", "mlp")
                    ]
                    hooks = [m.register_forward_hook(observe) for _, m in modules]
                    for _ in range(3):
                        saved.clear()
                        forward_layer(layer, x, *args)
                        detail["ops"].append([value for _, value in saved])
                    for hook in hooks:
                        hook.remove()
                    detail["names"] = [k for k, _ in saved]
                    print("observed", i, j, detail["changed"], flush=True)
                    print(json.dumps(detail), file=log, flush=True)
                    return
                print(json.dumps(detail), file=log, flush=True)
                xs.append(y)
            layer.to_empty(device="meta")
            current = xs
            print("matched", i, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
