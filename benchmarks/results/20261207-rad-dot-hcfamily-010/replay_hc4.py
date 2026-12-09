"""Checkpoint-backed replay of the second preselected HyperConnection site."""
import json
from pathlib import Path


def replay_hc4(event, module, residual, attention, injection, x, output, normalize):
    import torch
    from safetensors import safe_open
    from replay_gemm import ROOT, digest

    label, owner, row, position, token = event
    if label not in ("solo-trace", "mixed-oracle-trace"):
        return
    rank = torch.distributed.get_rank()
    geometry = 1 if label == "solo-trace" else 1418
    if row != 0 or position != 12298 or tuple(x.shape) != (geometry, 8192):
        raise ValueError("layer-4 HC owner geometry differs")
    with (ROOT / "frozen" / f"hc4-rank{rank}.jsonl").open() as stream:
        records = {r["boundary"].removeprefix("hc4:"): r for line in stream
                   if (r := json.loads(line))["label"] == label and r["boundary"].startswith("hc4:")}
    for name, tensor in (("residual", residual), ("preceding-layer-output", attention),
                         ("injection", injection), ("normalize", x), ("down", output)):
        saved = records[name]
        if (saved["position"], saved["token"], saved["row"]) != (position, token, row) or digest(tensor[row]) != saved["sha256"]:
            raise ValueError(f"layer-4 HC frozen boundary drift: {name}")
    _, isolated = normalize(residual[:1], attention[:1], injection[:1],
                           module.hc_norm.weight, module.config.rms_norm_eps, module.hc_count)
    if digest(isolated[0]) != records["normalize"]["sha256"]:
        raise ValueError("reconstructed layer-4 normalized row differs")

    linear = module.input_mix_weight_down_block_inject
    weight, low = linear.weight, module.hc_lowrank
    if weight.dtype != torch.bfloat16 or x.dtype != weight.dtype:
        raise ValueError("unexpected layer-4 projection dtype")
    model = Path("/model")
    prefix = "model.language_model.layers.4.attn_hyper_connection."
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    hashes = {}
    for key, view in (("input_mix_weight_down.weight", weight[:low]),
                      ("block_inject_weight.weight", weight[low:low + module.hc_count])):
        with safe_open(model / index[prefix + key], framework="pt", device="cpu") as source:
            hashes[key] = digest(source.get_tensor(prefix + key))
        if hashes[key] != digest(view):
            raise ValueError(f"layer-4 packed weight drift: {key}")

    mixed = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
    mixed.copy_(x)
    mixed[:1].copy_(isolated)
    if digest(mixed) != digest(x):
        raise ValueError("layer-4 peer matrix differed")
    measured = linear(mixed)[0].detach().cpu()
    skinny = linear(isolated)[0].detach().cpu()
    if not torch.equal(measured[:low], output[row].detach().cpu()):
        raise ValueError("layer-4 replay differs from native low-rank output")
    if digest(measured[low:low + module.hc_count]) != records["result-injection"]["sha256"]:
        raise ValueError("layer-4 native injection changed")
    if not torch.equal(measured[low:low + module.hc_count], skinny[low:low + module.hc_count]):
        raise ValueError("layer-4 injection is not invariant for this witness")
    cpu_weight = weight[:low].detach().cpu().double()
    ref = torch.mv(cpu_weight, isolated[0].cpu().double())

    def compare(y):
        delta = y[:low].double() - ref
        return {
            "sha256": digest(y[:low]),
            "exact_bf16_reference": int((y[:low] == ref.to(y.dtype)).sum()),
            "relative_l2": float(delta.norm() / ref.norm()),
        }

    record = dict(label=label, rank=rank, position=position,
                  batch_shape=list(x.shape), batch_stride=list(x.stride()),
                  normalized_sha256=digest(isolated[0]), activation_sha256=digest(x),
                  weight_sha256=digest(weight), weight_dtype=str(weight.dtype),
                  weight_shape=list(weight.shape), weight_stride=list(weight.stride()),
                  linear_method=type(linear.quant_method).__name__,
                  checkpoint=hashes, matched=compare(measured), solo=compare(skinny),
                  injection_sha256=digest(measured[low:low+module.hc_count]),
                  compared_elements=low, differing_elements=int((measured[:low] != skinny[:low]).sum()))
    with (ROOT / f"hc4-replay-{label}-rank{rank}.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
