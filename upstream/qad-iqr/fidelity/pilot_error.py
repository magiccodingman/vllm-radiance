"""Compare INT4 pilots on identical independent teacher activations.

Measure each encoded artifact even if descriptors are identical. Damping
and calibration changes need not be reflected in a runtime descriptor.
"""

import hashlib
import json
import sys
from copy import copy
from pathlib import Path

import numpy as np
import torch
from floor import (
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    Source,
    load,
)
from hidden import batches, forward_layer
from score import panel

from candidate import Candidate
from device_bound import bound
from multiscale import LAYERS
from pricing.prices import BASE, BASE_SHA, LOW, OLD

SITES = ("attn_q", "attn_gate", "ffn_down", "ffn_gate_up")


def pilot(tag):
    if tag not in ("original", "low", "high", "damp", "cd", "multi"):
        raise ValueError(tag)
    path = Path(f"/models/pilot_{tag}.rad")
    assert not path.with_suffix(".rad.journal").exists()
    c = Candidate("INT4", path, True)
    assert c.sha == Path(f"manifests/pilot_{tag}.sha256").read_text().split()[0]
    assert c.obj.meta.get("radiance.rtn-without-calib") in [(1, 0), (2, "0")]
    for i in LAYERS:
        for site in SITES:
            row = c.obj.items[f"blk.{i}.{site}.weight"]
            assert "codes=u3" in c.obj.string(row[2]) and row[14] >= 4
    return c


@torch.inference_mode()
def run(tags):
    bound()
    assert tags[0] == "original" and len(set(tags)) == len(tags) > 1
    donors = {t: pilot(t) for t in tags}
    lower = Candidate("INT4", OLD / LOW, True)
    base = Candidate("INT4", OLD / BASE)
    assert base.sha == BASE_SHA
    selected = {}
    archived = copy(lower)
    archived.read = lambda key: selected[key].read(key)
    donors["archived"] = archived
    for i in LAYERS:
        for site in SITES:
            key = f"blk.{i}.{site}.weight"
            a = donors["original"].obj
            selected[key] = (
                base
                if base.obj.enc(base.obj.items[key]) == a.enc(a.items[key])
                else lower
            )
            b = selected[key].obj
            assert a.enc(a.items[key]) == b.enc(b.items[key])
    src = Source("INT4")
    docs, _, ids = panel("screen")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    emb = torch.empty(
        (cfg.vocab_size, cfg.hidden_size), device="cuda", dtype=torch.bfloat16
    )
    for j in range(0, len(emb), 2048):
        emb[j : j + 2048] = src.get(
            "model.language_model.embed_tokens.weight", "cuda", slice(j, j + 2048)
        )
    states = [
        model.embed_tokens.embed_norm(emb[t]) for t, _ in batches(docs, ids, "cuda")
    ]
    del emb
    report = {
        "sha256": {t: c.sha for t, c in donors.items() if t != "archived"},
        "screen": hashlib.sha256(np.array(ids, dtype="<i4").tobytes()).hexdigest(),
        "sites": {},
        "archived_origins": {key: c.sha for key, c in selected.items()},
    }
    for i, layer in enumerate(model.layers):
        load(layer, src, f"model.language_model.layers.{i}.")
        captured = {}
        handles = []
        if i in LAYERS:

            def collect(name, captured=captured):
                def tap(mod, args, out):
                    captured.setdefault(name, []).append(
                        (args[0].flatten(0, 1), out.flatten(0, 1))
                    )

                return tap

            sites = {}
            for site in SITES:
                key = f"blk.{i}.{site}.weight"
                names = [
                    p["tensor"].split(f"layers.{i}.")[1].removesuffix(".weight")
                    for p in donors["original"].plan[key]["pieces"]
                ]
                sites[key] = names
                handles.extend(
                    layer.get_submodule(n).register_forward_hook(collect(n))
                    for n in names
                )
        window = (
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
        )
        for j, x in enumerate(states):
            states[j] = forward_layer(
                layer, x, cfg.layer_rope_theta[i], window, rope, 1024
            )
        for h in handles:
            h.remove()
        layer.to_empty(device="meta")
        if i in LAYERS:
            for key, names in sites.items():
                sums = {}
                for tag, c in donors.items():
                    w = c.read(key).cuda()
                    err = total = 0.0
                    count = 0
                    for pieces in zip(*(captured[n] for n in names), strict=True):
                        x = pieces[0][0]
                        assert all(torch.equal(x, p[0]) for p in pieces)
                        ref = torch.cat([p[1] for p in pieces], dim=-1)
                        for a, b in zip(x.split(512), ref.split(512), strict=True):
                            error = torch.nn.functional.linear(a, w).float() - b.float()
                            err += error.square().sum().item()
                            total += b.float().square().sum().item()
                            count += len(a)
                    assert count == len(ids) - len(docs) and 0 < err < total
                    sums[tag] = err / total
                    del w
                report["sites"][key] = {
                    "tokens": count,
                    "relative_squared_error": sums,
                    "ratio": {tag: e / sums["original"] for tag, e in sums.items()},
                }
                print(key, report["sites"][key]["ratio"], flush=True)
        if i == max(LAYERS):
            break
    assert len(report["sites"]) == len(LAYERS) * len(SITES)
    with Path("evaluation", "probe_" + "_".join(tags) + ".json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    run(sys.argv[1:])
