"""Paired development ablation of decoded native planes and rotated INT8 activations.
Keep the same QAD BF16 head, embeddings and HF attention in all arms.
"""

from floor import (
    Source,
    ROOT,
    load,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    project,
)
from planes import Packed, fwht
from score import panel, dist, summary, read
from hidden import batches
from torch.nn import functional as F
from pathlib import Path
import torch, json, sys, time


def projection(x, w, group=0):
    z = fwht(x).reshape(x.shape)
    if group:
        z = z.unflatten(-1, (-1, group))
        scale = (z.abs().amax(-1, keepdim=True) / 127).clamp_min(1.0e-30)
        z = ((z / scale).round().clamp(-127, 127) * scale).flatten(-2)
    return F.linear(z, w).bfloat16()


def relative(a, b):
    return ((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-20)).item()


def runlayer(layer, x, pos, pe, weights, group, collect=None):
    handles = []

    def hook(name, w):
        def rep(m, args, orig):
            z = projection(args[0], w, group)
            if collect is not None:
                collect[name] = relative(orig, z)
            return z

        return rep

    try:
        for key, w in weights.items():
            handles.append(layer.get_submodule(key).register_forward_hook(hook(key, w)))
        return layer(x, attention_mask=None, position_ids=pos, position_embeddings=pe)
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def run(recipe, kind, phase="complete"):
    src = Source(kind)
    pack = Packed(recipe, phase, kind)
    docs, y, raw = panel("development")
    ((ids, _),) = batches(docs, raw, "cuda")
    assert ids.shape == (4, 192)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    unique, index = ids.unique(return_inverse=True)
    matrix = torch.stack(
        [
            src.get(
                "model.language_model.embed_tokens.weight", "cuda", slice(i, i + 1)
            )[0]
            for i in unique.tolist()
        ]
    )
    initial = model.embed_tokens.embed_norm(matrix[index])
    pos = torch.arange(ids.size(1), device="cuda").unsqueeze(0)
    pe = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")(initial, pos)
    states = {
        k: initial for k in ("control", "weights", "a8", "attention_only", "mlp_only")
    }
    report = dict(
        recipe=recipe,
        kind=kind,
        phase=phase,
        layers=[],
        method="HF SDPA plus FP32 replay of native rotated coefficients, head unchanged",
    )
    for i, layer in enumerate(model.layers):
        t = time.monotonic()
        load(layer, src, f"model.language_model.layers.{i}.")
        w = pack.layer(i, "cuda")
        rot = pe if cfg.layer_rope_theta[i] else None
        group = 256 if recipe == "iq8r" else 128
        local = {}
        x = states["control"]
        states["control"] = runlayer(layer, x, pos, rot, {}, 0)
        same = runlayer(layer, x, pos, rot, w, 0, local)
        for arm in ("weights", "a8", "attention_only", "mlp_only"):
            target = (
                w
                if arm in ("weights", "a8")
                else {
                    k: v
                    for k, v in w.items()
                    if k.startswith("self_attn." if arm == "attention_only" else "mlp.")
                }
            )
            states[arm] = runlayer(
                layer, states[arm], pos, rot, target, group if arm == "a8" else 0
            )
        report["layers"].append(
            dict(
                layer=i,
                isolated_projection_l2=local,
                isolated_layer_l2=relative(states["control"], same),
                cumulative={
                    k: relative(states["control"], v)
                    for k, v in states.items()
                    if k != "control"
                },
            )
        )
        del w, target, same
        layer.to_empty(device="meta")
        print(
            i,
            time.monotonic() - t,
            report["layers"][-1]["isolated_layer_l2"],
            flush=True,
        )
        if phase == "pilot":
            break
    if phase == "complete":
        load(model.norm, src, "model.language_model.norm.")
        head = torch.empty(
            src.config["vocab_size"],
            src.config["hidden_size"],
            device="cuda",
            dtype=torch.bfloat16,
        )
        for i in range(0, len(head), 8192):
            head[i : i + 8192] = src.get("lm_head.weight", "cuda", slice(i, i + 8192))
        native = ROOT / f"scratch/{kind}-{recipe}-development-bf16-256"
        refs = {
            "prior_control": read(
                f"scratch/{kind}-development-weights.pt", docs, y, raw
            )
        }
        if (native / "kld.json").exists():
            refs["native"] = read(native, docs, y, raw)
        for k, v in states.items():
            h = model.norm(v).flatten(0, 1)
            refs[k] = project(src, h, "weights", head).cpu()
        pairs = [
            ("prior_control", "control"),
            ("control", "weights"),
            ("control", "a8"),
            ("weights", "a8"),
            ("control", "attention_only"),
            ("control", "mlp_only"),
        ]
        if "native" in refs:
            pairs.extend([("control", "native"), ("a8", "native")])
        if recipe == "iq8r":
            # Read the actual encoded head. Separate output weight loss from trunk A8.
            r, c = head.shape
            code = pack.array("output.weight", 0, "i1", (r, c))
            scale = pack.array("output.weight", 1, "<i2", (r, c // 128)).view(
                torch.bfloat16
            )
            for start in range(0, r, 4096):
                sl = slice(start, start + 4096)
                w = code[sl].cuda().float().unflatten(-1, (-1, 128))
                head[sl] = (
                    (w * scale[sl].cuda().float()[:, :, None]).flatten(1).bfloat16()
                )
            for key in ("control", "a8"):
                h = model.norm(states[key]).flatten(0, 1)
                refs[key + "_i8head"] = project(src, h, "weights", head).cpu()
                pairs.append((key, key + "_i8head"))
            pairs.append(("control", "a8_i8head"))
            if "native" in refs:
                pairs.append(("a8_i8head", "native"))
        report["comparisons"] = {}
        for a, b in pairs:
            out = torch.cat(
                [
                    dist(p.cuda(), q.cuda(), l.cuda())
                    for p, q, l in zip(
                        refs[a].split(64), refs[b].split(64), y.split(64), strict=True
                    )
                ]
            )
            report["comparisons"][a + "->" + b] = summary(out)
            print(a, b, summary(out), flush=True)
    report["peak_alloc"] = torch.cuda.max_memory_allocated()
    (ROOT / f"evaluation/{kind}-{recipe}-{phase}-replay.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
