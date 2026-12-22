"""Stream per-layer unrotated Muse calibration moments for libquant."""

from floor import (
    Source,
    ROOT,
    MuseGlimmerTextModel,
    MuseGlimmerTextConfig,
    MuseGlimmerTextRotaryEmbedding,
    load,
)
import torch, json, struct, hashlib, time, sys, shutil, numpy as np
from pathlib import Path

SITES = {
    "self_attn.q_proj": ["attn_q", "attn_gate", "attn_k", "attn_v"],
    "self_attn.o_proj": ["attn_output"],
    "mlp.gate_proj": ["ffn_gate_up"],
    "mlp.down_proj": ["ffn_down"],
}


@torch.inference_mode()
def run(kind, pilot):
    src = Source(kind)
    dst = ROOT / "calibration" / (kind + ("-pilot" if pilot else "-full"))
    dst.mkdir(exist_ok=True)
    data = (ROOT / "calibration/inputs/expected.i32").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert (
        digest
        == json.loads((ROOT / "manifests/corpus.json").read_text())["calib"]["ids"]
    )
    ids = (
        torch.from_numpy(np.frombuffer(data, dtype="<i4").copy()).view(-1, 1024).cuda()
    )
    if pilot:
        ids = ids[:4]
    if not pilot:
        assert shutil.disk_usage(dst).free > 220 * 2**30
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    assert cfg.sliding_window >= ids.shape[1]
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    pos = torch.arange(ids.size(1), device="cuda").unsqueeze(0)
    emb = torch.empty(
        (cfg.vocab_size, cfg.hidden_size), device="cuda", dtype=torch.bfloat16
    )
    for j in range(0, cfg.vocab_size, 2048):
        emb[j : j + 2048] = src.get(
            "model.language_model.embed_tokens.weight", "cuda", slice(j, j + 2048)
        )
    states = model.embed_tokens.embed_norm(emb[ids])
    del emb
    pe = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")(states[:1], pos)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(source=kind, input=digest, shape=list(ids.shape), layers=[])
    for i, layer in enumerate(model.layers):
        if pilot and i >= 1:
            break
        start = time.monotonic()
        assert shutil.disk_usage(dst).free > 105 * 2**30
        load(layer, src, f"model.language_model.layers.{i}.")
        moments = {}
        handles = []
        counts = {}
        summary = {}

        def capture(site):
            def tap(module, args):
                x = args[0].flatten(0, 1).float()
                assert x.ndim == 2 and x.shape[1] == module.in_features
                if site not in moments:
                    moments[site] = x.T @ x
                    counts[site] = 0
                    if pilot:
                        sample = x[:, ::129].double()
                        torch.testing.assert_close(
                            moments[site][::129, ::129].double(),
                            sample.T @ sample,
                            rtol=2e-5,
                            atol=2e-3,
                        )
                else:
                    moments[site].addmm_(x.T, x)
                counts[site] += x.size(0)

            return tap

        for site in SITES:
            handles.append(
                layer.get_submodule(site).register_forward_pre_hook(capture(site))
            )
        for chunk in states.split(4):
            y = layer(
                chunk,
                attention_mask=None,
                position_ids=pos,
                position_embeddings=pe if cfg.layer_rope_theta[i] else None,
            )
            chunk.copy_(y)
        assert torch.isfinite(states).all()
        for h in handles:
            h.remove()
        layer.to_empty(device="meta")
        for site, names in SITES.items():
            g = moments.pop(site)
            k = g.shape[-1]
            assert (
                counts[site] == ids.numel()
                and torch.isfinite(g).all()
                and (g.diag() >= 0).all()
            )
            head = struct.pack("<8sIIQII", b"RADGRAM2", k, 0, counts[site], 0, 0)
            file = dst / f"gram.r0.blk.{i}.{names[0]}.bin"
            a = g.cpu().numpy()
            checksum = hashlib.sha256(head)
            checksum.update(memoryview(a))
            summary[site] = dict(
                width=k, sha256=checksum.hexdigest(), trace=g.diag().sum().item()
            )
            if not pilot:
                with file.with_suffix(".tmp").open("wb") as f:
                    f.write(head)
                    a.tofile(f)
                file.with_suffix(".tmp").replace(file)
                for name in names[1:]:
                    alias = dst / f"gram.r0.blk.{i}.{name}.bin"
                    alias.unlink(missing_ok=True)
                    alias.hardlink_to(file)
            del g, a
        summary["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        summary["seconds"] = time.monotonic() - start
        report["layers"].append(summary)
        (dst / "progress.json").write_text(json.dumps(report, indent=2))
        print(i, summary, flush=True)
    (dst / "complete.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    assert sys.argv[2] in ("pilot", "full")
    run(sys.argv[1], sys.argv[2] == "pilot")
