"""Replay one authenticated native HC projection without changing its output."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path("/width-layer-captures")
FROZEN = ROOT / "frozen"


def raw(tensor):
    import torch

    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def digest(tensor):
    return sha256(raw(tensor)).hexdigest()


def replay(module, residual, attention, injection, xn, native_lowrank, combine_norm):
    import torch
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    event = getattr(context, "radiance_hc_event", None)
    if event is None:
        return
    label, request, row, position, token = event
    rank = torch.distributed.get_rank()
    expected_rows = {"solo-trace": 1, "mixed-trace": 1418}[label]
    path = FROZEN / f"hc-rank{rank}.jsonl"
    frozen = {x["boundary"]: x for line in path.open()
              if (x := json.loads(line))["label"] == label}
    if ((row, position, token, expected_rows) !=
        (frozen["normalize"]["row"], frozen["normalize"]["position"],
         frozen["normalize"]["token"], xn.shape[0])):
        raise ValueError("mismatched replay geometry or forced position")
    values = []
    for key, src in zip(("residual", "attention", "injection"),
                        (residual, attention, injection), strict=True):
        data = (FROZEN / f"{label}-rank{rank}-{key}.bin").read_bytes()
        if sha256(data).hexdigest() != frozen[key]["sha256"] or raw(src[row]) != data:
            raise ValueError(f"frozen {key} does not match the live owner")
        values.append(torch.frombuffer(bytearray(data), dtype=src.dtype)
                      .reshape(1, *src.shape[1:]).to(src.device))
    _, normalized = combine_norm(*values, module.hc_norm.weight,
                                module.config.rms_norm_eps, module.hc_count)
    nd = frozen["normalize"]["sha256"]
    if digest(normalized[0]) != nd or digest(xn[row]) != nd:
        raise ValueError("native or reconstructed normalized input digest differs")
    if digest(native_lowrank[row]) != frozen["down"]["sha256"]:
        raise ValueError("untouched native low-rank result differs")
    linear = module.input_mix_weight_down_block_inject
    weight = linear.weight
    low = module.hc_lowrank
    if weight.dtype != xn.dtype or weight.dtype != torch.bfloat16:
        raise ValueError("unexpected down projection dtype")
    from safetensors import safe_open

    model = Path("/model")
    prefix = "model.language_model.layers.3.mlp_hyper_connection."
    keys = [prefix + name for name in ("input_mix_weight_down.weight", "block_inject_weight.weight")]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    digests = {}
    for key, bound in zip(keys, (weight[:low], weight[low:low + module.hc_count]), strict=True):
        with safe_open(model / index[key], framework="pt", device="cpu") as handle:
            source = handle.get_tensor(key)
            checkpoint = digest(source)
        if checkpoint != digest(bound):
            raise ValueError(f"packed weight slice differs from checkpoint: {key}")
        digests[key] = checkpoint

    # Reuse all real peer rows, preserving the native packed activation layout.
    matrix = torch.empty_strided(xn.shape, xn.stride(), dtype=xn.dtype, device=xn.device)
    matrix.copy_(xn)
    matrix[row:row + 1].copy_(normalized)
    if digest(matrix) != digest(xn):
        raise ValueError("reconstructed matrix differs from the native batch")
    matched = linear(matrix)[row, :low].detach().cpu()
    solo = linear(normalized)[0, :low].detach().cpu()
    reference = torch.mv(weight[:low].detach().cpu().double(), normalized[0].cpu().double())
    def compare(x):
        difference = x.double() - reference
        return dict(sha256=digest(x), max_abs=float(difference.abs().max()),
                    relative_l2=float(difference.norm() / reference.norm()),
                    exact_bf16_reference=int((x == reference.to(x.dtype)).sum()))

    native = native_lowrank[row].detach().cpu()
    observed = dict(label=label, rank=rank, position=position,
                    batch_shape=list(matrix.shape), batch_stride=list(matrix.stride()),
                    row=row, normalized_sha256=nd, weight_sha256=digest(weight),
                    weight_dtype=str(weight.dtype), weight_shape=list(weight.shape),
                    weight_stride=list(weight.stride()), checkpoint=digests,
                    linear_method=type(linear.quant_method).__name__,
                    native=compare(native), matched=compare(matched), solo=compare(solo),
                    differing_elements=int((matched != solo).sum()), compared_elements=low,
                    native_match=torch.equal(matched, native))
    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:
        json.dump(observed, stream, indent=2)
        stream.write("\n")
