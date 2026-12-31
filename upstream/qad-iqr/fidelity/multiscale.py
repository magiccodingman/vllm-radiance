"""Hold token identities fixed. Vary context boundaries for three encoding probes."""

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import torch
from floor import (
    ROOT,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    Source,
    load,
)
from grams import SITES

from device_bound import bound

LAYERS = (7, 32, 46)


def batches(ids):
    # Within each group of 4 original examples, split one, leave one, join two.
    for packet in ids.reshape(-1, 4, 1024):
        yield packet[:1].reshape(2, 512)
        yield packet[1:2]
        yield packet[2:].reshape(1, 2048)


@torch.inference_mode()
def main(full=False):
    layers = range(52) if full else LAYERS
    if full:
        assert shutil.disk_usage("calibration").free > 180 * 2**30
    bound()
    data = (ROOT / "calibration/inputs/expected.i32").read_bytes()
    token_sha = hashlib.sha256(data).hexdigest()
    assert (
        token_sha
        == json.loads((ROOT / "manifests/corpus.json").read_text())["calib"]["ids"]
    )
    ids = torch.tensor(
        np.frombuffer(data, dtype="<i4").copy(), device="cuda", dtype=torch.long
    )
    seq = list(batches(ids))
    assert (
        torch.equal(torch.cat([t.flatten() for t in seq]), ids)
        and ids.numel() == 131072
    )
    src = Source("INT4")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    assert cfg.sliding_window >= 2048
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    emb = torch.empty(
        (cfg.vocab_size, cfg.hidden_size), device="cuda", dtype=torch.bfloat16
    )
    for j in range(0, len(emb), 2048):
        emb[j : j + 2048] = src.get(
            "model.language_model.embed_tokens.weight", "cuda", slice(j, j + 2048)
        )
    positions = {}
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    groups = []
    for n in (512, 1024, 2048):
        tokens = torch.cat([x for x in seq if x.size(1) == n])
        pos = torch.arange(n, device="cuda")[None]
        positions[n] = (pos, rope(emb[:1], pos))
        groups.append(model.embed_tokens.embed_norm(emb[tokens]))
    del emb
    dst = Path("calibration/INT4-multi-full" if full else "calibration/INT4-multi")
    dst.mkdir(exist_ok=False)
    report = {
        "input": token_sha,
        "source": "INT4",
        "shapes": [list(s.shape[:2]) for s in groups],
        "layers": {},
    }
    torch.backends.cuda.matmul.allow_tf32 = False
    for i, layer in enumerate(model.layers):
        load(layer, src, f"model.language_model.layers.{i}.")
        grams = {}
        counts = {}

        def capture(site, grams=grams, counts=counts):
            def hook(mod, args):
                x = args[0].flatten(0, 1).float()
                if site in grams:
                    grams[site].addmm_(x.T, x)
                else:
                    grams[site] = x.T @ x
                counts[site] = counts.get(site, 0) + len(x)

            return hook

        hooks = []
        if i in layers:
            hooks = [
                layer.get_submodule(k).register_forward_pre_hook(capture(k))
                for k in SITES
                if k != "self_attn.o_proj"
            ]
        for group in groups:
            pos, pe = positions[group.shape[1]]
            for x in group.split(4096 // group.shape[1]):
                y = layer(
                    x,
                    attention_mask=None,
                    position_ids=pos,
                    position_embeddings=pe if cfg.layer_rope_theta[i] else None,
                )
                x.copy_(y)
            assert torch.isfinite(group).all()
        for h in hooks:
            h.remove()
        layer.to_empty(device="meta")
        if hooks:
            assert len(grams) == 3
            rec = {}
            for key, g in grams.items():
                assert (
                    counts[key] == ids.numel()
                    and torch.isfinite(g).all()
                    and (g.diag() >= 0).all()
                )
                head = struct.pack(
                    "<8sIIQII", b"RADGRAM2", len(g), 0, counts[key], 0, 0
                )
                name = dst / f"gram.r0.blk.{i}.{SITES[key][0]}.bin"
                a = g.cpu().numpy()
                sha = hashlib.sha256(head)
                sha.update(memoryview(a))
                with name.open("xb") as f:
                    f.write(head)
                    a.tofile(f)
                if key == "self_attn.q_proj":
                    (dst / f"gram.r0.blk.{i}.attn_gate.bin").hardlink_to(name)
                rec[key] = sha.hexdigest()
                del a
            report["layers"][i] = rec
            del g
        print(i, torch.cuda.max_memory_allocated(), flush=True)
        if i == max(layers):
            break
    (dst / "complete.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
