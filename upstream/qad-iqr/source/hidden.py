"""Cache normalized HF teacher states only, regenerating complete output logits at grading time."""

import json, hashlib, sys, time
import torch
from floor import (
    Source,
    ROOT,
    load,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    project,
)
from score import panel


class History:
    def __init__(self, window):
        self.window = window
        self.k = self.v = None

    def update(self, k, v, layer_idx):
        if self.k is not None:
            k = torch.cat((self.k, k), dim=-2)
            v = torch.cat((self.v, v), dim=-2)
        keep = -(self.window - 1) if self.window else 0
        self.k, self.v = k[..., keep:, :], v[..., keep:, :]
        return k, v


def mask(start, end, window, device):
    first = max(0, start - window + 1) if window else 0
    q = torch.arange(start, end, device=device)[:, None]
    k = torch.arange(first, end, device=device)
    valid = k <= q
    if window:
        valid.logical_and_(k > q - window)
    return valid[None, None, :, :]


def batches(docs, ids, device):
    result = []
    offset = 0
    for d in docs:
        n = d["tokens"]
        x = ids[offset : offset + n - 1]
        if not result or len(x) != len(result[-1][0][0]) or len(result[-1]) >= 4:
            result.append([])
        result[-1].append((x, d["score_from"]))
        offset += n
    assert offset == len(ids)
    return [
        (torch.tensor([x for x, _ in b], device=device), [i for _, i in b])
        for b in result
    ]


def forward_layer(layer, x, local, window, rope, chunk):
    n = x.size(1)
    if n <= chunk:
        pos = torch.arange(n, device=x.device).unsqueeze(0)
        return layer(
            x,
            attention_mask=None,
            position_ids=pos,
            position_embeddings=rope(x, pos) if local else None,
        )
    cache = History(window)
    output = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        pos = torch.arange(start, end, device=x.device).unsqueeze(0)
        q = x[:, start:end]
        y = layer(
            q,
            attention_mask=mask(start, end, window, x.device),
            position_ids=pos,
            position_embeddings=rope(q, pos) if local else None,
            past_key_values=cache,
        )
        output.append(y)
    return torch.cat(output, 1)


@torch.inference_mode()
def run(kind, which, chunk, variant="weights"):
    assert variant == "weights"
    src = Source(kind)
    docs, labels, raw = panel(which)
    b = batches(docs, raw, "cuda")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    assert 0 < chunk <= cfg.sliding_window
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    embedding = torch.empty(
        (cfg.vocab_size, cfg.hidden_size), device="cuda", dtype=torch.bfloat16
    )
    for i in range(0, cfg.vocab_size, 4096):
        embedding[i : i + 4096] = src.get(
            "model.language_model.embed_tokens.weight", "cuda", slice(i, i + 4096)
        )
    states = [model.embed_tokens.embed_norm(embedding[x]) for x, _ in b]
    del embedding
    for i, layer in enumerate(model.layers):
        load(layer, src, f"model.language_model.layers.{i}.")
        window = (
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
        )
        for j, x in enumerate(states):
            states[j] = forward_layer(
                layer, x, cfg.layer_rope_theta[i], window, rope, chunk
            )
        layer.to_empty(device="meta")
        if i % 4 == 0:
            print(
                kind,
                which,
                i,
                time.monotonic(),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    load(model.norm, src, "model.language_model.norm.")
    rows = torch.cat(
        [
            x[start:]
            for s, (_, starts) in zip(states, b, strict=True)
            for x, start in zip(s, starts, strict=True)
        ]
    )
    rows = model.norm(rows)
    assert rows.shape == (len(labels), cfg.hidden_size) and torch.isfinite(rows).all()
    item = dict(
        kind=kind,
        variant=variant,
        which=which,
        docs=docs,
        chunk=chunk,
        source=json.loads((ROOT / f"manifests/{kind}.json").read_text())["sha"],
        ids=raw,
        normalized=rows.cpu(),
    )
    prefix = kind if variant == "weights" else kind + "-" + variant
    path = ROOT / f"scratch/{prefix}-{which}-{chunk}.hidden"
    assert not path.exists()
    torch.save(item, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    if (
        which == "development"
        and not (ROOT / f"scratch/{kind}-development-weights.pt").exists()
    ):
        torch.save(
            project(src, rows, "weights").cpu(),
            ROOT / f"scratch/{kind}-development-weights.pt",
        )
        (ROOT / f"evaluation/{kind}-development.json").write_text(
            json.dumps(dict(ids=[raw], documents=[d["source"] for d in docs]))
        )
    elif which == "development":
        ref = torch.load(
            ROOT / f"scratch/{kind}-development-weights.pt",
            map_location="cpu",
            weights_only=True,
        )
        logits = project(src, rows, "weights")
        print(
            "stored control logit discrepancies",
            int((ref != logits.cpu()).sum()),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), *sys.argv[4:])
