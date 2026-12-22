"""Make a converter-only, losslessly unpacked text view with decoded vision."""

from weights import Source, ROOT
import json, sys, shutil, hashlib, torch
from safetensors.torch import save_file
from safetensors import safe_open


def vision(src, k):
    if src.kind == "NVFP4":
        if k + "_scale_inv" in src.index:
            w = src.read(k)
            e = src.read(k + "_scale_inv")
            assert (
                w.dtype == torch.float8_e4m3fn
                and e.dtype == torch.uint8
                and w.shape[1] == 32 * e.shape[1]
                and (e != 255).all()
            )
            return (
                torch.ldexp(
                    w.float().reshape(*e.shape, 32), e.int().unsqueeze(-1) - 127
                )
                .flatten(1)
                .bfloat16()
            )
        if k + "_scale" in src.index:
            from weights import unpack

            return unpack(src.kind, *src.raw(k))
        return src.read(k)
    if k + "_scale" not in src.index:
        return src.read(k)
    if src.kind != "INT4":
        raise ValueError(k)
    sf = src.read(k + "_scale").float()[..., None]
    if k + "_packed" in src.index:
        q = src.read(k + "_packed")
        low = src.read(k + "_min").float()[..., None]
        return (
            (torch.stack([q & 15, q >> 4], -1).float().view(len(q), -1, 32) * sf + low)
            .flatten(1)
            .bfloat16()
        )
    q = src.read(k)
    assert q.dtype == torch.int8
    return (q.float().view(len(q), -1, 32) * sf).flatten(1).bfloat16()


def get(src, k):
    if k.startswith("model.vision"):
        return vision(src, k)
    if k not in ["lm_head.weight", "model.language_model.embed_tokens.weight"]:
        return src.get(k)
    n = src.config["vocab_size"]
    w = torch.empty((n, src.config["hidden_size"]), dtype=torch.bfloat16)
    for i in range(0, n, 2048):
        w[i : i + 2048] = src.get(k, "cpu", slice(i, i + 2048))
    return w


def main(kind):
    src = Source(kind)
    dest = ROOT / "scratch" / f"{kind}-unpacked"
    dest.mkdir(exist_ok=True)
    assert kind in ("INT4", "NVFP4")
    orig = Source("BF16")
    assert src.config == orig.config
    index = dict(metadata={"total_size": 0}, weight_map={})
    hashes = {}
    for name in sorted(set(orig.index.values())):
        p = dest / name
        keys = [k for k, v in orig.index.items() if v == name]
        if not p.exists():
            assert shutil.disk_usage(dest).free > 130 * 2**30
            data = {k: get(src, k) for k in keys}
            assert all(
                v.dtype == torch.bfloat16
                and all(
                    torch.isfinite(block).all() for block in v.view(-1).split(4000000)
                )
                for v in data.values()
            )
            save_file(data, str(p) + ".tmp", metadata={"format": "pt"})
            del data
            (dest / (name + ".tmp")).rename(p)
        with safe_open(p, framework="pt") as f:
            assert set(f.keys()) == set(keys)
            for k in keys:
                t = f.get_slice(k)
                assert t.get_dtype() == "BF16"
                index["metadata"]["total_size"] += 2 * __import__("math").prod(
                    t.get_shape()
                )
                index["weight_map"][k] = name
        with p.open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
        print(name, hashes[name], flush=True)
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "processor_config.json",
        "chat_template.jinja",
        "LICENSE",
        "USAGE_POLICY.md",
    ]:
        if name == "config.json":
            config = json.loads((src.path / name).read_text())
            del config["quantization_config"]
            (dest / name).write_text(json.dumps(config, indent=2))
        else:
            shutil.copyfile(src.path / name, dest / name)
    (dest / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (ROOT / f"manifests/{kind}-unpacked.json").write_text(
        json.dumps(
            dict(
                source=kind, hashes=hashes, weight_bytes=index["metadata"]["total_size"]
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
