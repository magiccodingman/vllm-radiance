"""Bounded single-GPU packed-weight replay paired with GPU teachers."""

import json
import sys
import time

import torch
from floor import (
    ROOT,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    Source,
)
from hidden import batches, forward_layer

from candidate import Candidate


@torch.inference_mode()
def run(kind, which, path):
    chunk = 1024
    c = Candidate(kind, ROOT / path)
    tag = c.path.stem
    target = ROOT / f"scratch/{tag}-gpu-{which}-{chunk}.hidden"
    assert not target.exists()
    from score import panel

    src = Source(kind)
    docs, labels, raw = panel(which)
    b = batches(docs, raw, "cuda")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    assert 0 < chunk <= cfg.sliding_window
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    embedding = c.vocab("token_embd.weight").cuda()
    states = [model.embed_tokens.embed_norm(embedding[x]) for x, _ in b]
    del embedding
    ckpt = ROOT / f"scratch/{tag}-gpu-{which}-{chunk}.checkpoint"
    first = 0
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert (
            saved["artifact"] == c.sha and saved["ids"] == raw and saved["docs"] == docs
        )
        assert (
            saved["revision"]
            == json.loads((ROOT / f"manifests/{kind}.json").read_text())["sha"]
        )
        states = [x.cuda() for x in saved["states"]]
        first = saved["count"]
        del saved
    for i, layer in enumerate(model.layers):
        if i < first:
            continue
        start = time.monotonic()
        c.load_layer(layer, i)
        layer.cuda()
        window = (
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
        )
        for j, x in enumerate(states):
            states[j] = forward_layer(
                layer, x, cfg.layer_rope_theta[i], window, rope, chunk
            )
        layer.to_empty(device="meta")
        print("completed", kind, i, time.monotonic() - start, flush=True)
        if which == "heldout" and (i + 1) % 8 == 0:
            torch.save(
                {
                    "artifact": c.sha,
                    "states": states,
                    "docs": docs,
                    "ids": raw,
                    "count": i + 1,
                    "revision": json.loads(
                        (ROOT / f"manifests/{kind}.json").read_text()
                    )["sha"],
                },
                ckpt.with_suffix(".tmp"),
            )
            ckpt.with_suffix(".tmp").replace(ckpt)
        if i % 4 == 0:
            print(
                kind,
                which,
                i,
                time.monotonic(),
                torch.cuda.max_memory_reserved(),
                flush=True,
            )
    model.norm.load_state_dict(
        {"weight": c.read("output_norm.weight").cuda()}, strict=True, assign=True
    )
    rows = torch.cat(
        [
            x[start:]
            for s, (_, starts) in zip(states, b, strict=True)
            for x, start in zip(s, starts, strict=True)
        ]
    )
    rows = model.norm(rows)
    assert rows.shape == (len(labels), cfg.hidden_size) and torch.isfinite(rows).all()
    item = {
        "kind": kind,
        "variant": "decoded-bf16-gpu",
        "artifact": c.sha,
        "artifact_path": path,
        "which": which,
        "docs": docs,
        "chunk": chunk,
        "source": json.loads((ROOT / f"manifests/{kind}.json").read_text())["sha"],
        "ids": raw,
        "normalized": rows.cpu(),
    }
    tmp = target.with_suffix(".writing")
    torch.save(item, tmp)
    tmp.replace(target)


if __name__ == "__main__":
    from device_bound import bound

    bound()
    run(*sys.argv[1:])
