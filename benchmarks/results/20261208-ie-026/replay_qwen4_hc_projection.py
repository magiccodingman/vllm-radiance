"""Isolate physical row count and graph execution for the stock layer-zero projection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(value):
    return sha256(value.detach().cpu().contiguous().view(__import__("torch").uint8)
                  .numpy().tobytes()).hexdigest()


def load_activations(root, rank):
    import torch

    def read_private(name, size):
        path = root / name
        info = path.stat()
        if info.st_mode & 0o077 or info.st_size != size:
            raise ValueError(f"unexpected capture mode or size: {name}")
        return path.read_bytes()

    receipt_path = root / f"decode-rank{rank}.json"
    if receipt_path.stat().st_size > 16 * 1024:
        raise ValueError("decode metadata exceeds bound")
    receipt = json.loads(read_private(receipt_path.name, receipt_path.stat().st_size))
    if (receipt["rank"], receipt["mode"], receipt["position"], receipt["padded"]) != (rank, "PIECEWISE", 20, 20):
        raise ValueError("not the matched layer-zero M20 witness")
    result = {}
    for stage, width in (("hc-normalized", 8192), ("hc-down", 256)):
        row, = [r for r in receipt["records"] if r["stage"] == stage]
        if row["shape"] != [20, width] or row["dtype"] != "torch.bfloat16":
            raise ValueError("unexpected stock capture geometry")
        data = read_private(f"rank{rank}-{stage}.raw", 20 * width * 2)
        value = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(20, width)
        if not torch.isfinite(value).all() or digest(value[0]) != row["row_sha256"]:
            raise ValueError("stock captured operand or output drift")
        result[stage] = value
    return result


def load_weight(model, *, layer=0, branch="mlp"):
    import torch
    from safetensors import safe_open

    prefix = f"model.language_model.layers.{layer}.{branch}_hyper_connection."
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    tensors = {}
    for suffix, rows in (("input_mix_weight_down.weight", 256), ("block_inject_weight.weight", 4)):
        key = prefix + suffix
        with safe_open(model / index[key], framework="pt", device="cpu") as source:
            tensor = source.get_tensor(key)
        if tensor.dtype != torch.bfloat16 or list(tensor.shape) != [rows, 8192]:
            raise ValueError(f"unexpected packed checkpoint component: {suffix}")
        tensors[suffix] = tensor
    packed = torch.zeros((272, 8192), dtype=torch.bfloat16)
    packed[:256].copy_(tensors["input_mix_weight_down.weight"])
    packed[256:260].copy_(tensors["block_inject_weight.weight"])
    return packed, {name: digest(value) for name, value in tensors.items()}


def replay(batch, weight, gemm):
    import torch

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(2):
            output = gemm(batch, weight, None)
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    eager = output[0].detach().cpu().clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = gemm(batch, weight, None)
    graph.replay()
    first = output[0].detach().cpu().clone()
    graph.replay()
    second = output[0].detach().cpu().clone()
    if not torch.equal(first.view(torch.int16), second.view(torch.int16)):
        raise ValueError("graph replay is not repeatable")
    return eager, first


def main():
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("eager_digest")
    args = parser.parse_args()
    torch.cuda.set_device(args.rank)
    stack = load_activations(args.capture, args.rank)
    weight, checkpoint = load_weight(args.model)
    batch = stack["hc-normalized"].cuda()
    packed = weight.cuda()
    m1, m20 = replay(batch[:1], packed, rocm_unquantized_gemm_impl), replay(
        batch, packed, rocm_unquantized_gemm_impl)
    serving = {"eager_m1": digest(m1[0][:256]) == args.eager_digest,
               "graph_m20": digest(m20[1][:256]) == digest(stack["hc-down"][0])}
    reference = torch.mv(weight[:256].double(), stack["hc-normalized"][0].double())
    rows = {}
    for m, candidates in ((1, m1), (20, m20)):
        for kind, out in zip(("eager", "graph"), candidates, strict=True):
            delta = out[:256].double() - reference
            rows[f"{m}-{kind}"] = {
                "down_sha256": digest(out[:256]), "injection_sha256": digest(out[256:260]),
                "words_vs_eager_m1": int((out[:256].view(torch.int16) != m1[0][:256].view(torch.int16)).sum()),
                "relative_l2_vs_fp64": float(delta.norm() / reference.norm()),
            }
    skinny_bits = m1[0][:256].view(torch.int16)
    padded_bits = m20[1][:256].view(torch.int16)
    different = (skinny_bits != padded_bits).nonzero().flatten().tolist()
    if len(different) != 1:
        raise ValueError("witness no longer has one different BF16 word")
    index, = different
    witness = dict(index=index, eager_bits=int(skinny_bits[index]) & 0xffff,
                   padded_bits=int(padded_bits[index]) & 0xffff,
                   reference_fp64=float(reference[index]))
    print(json.dumps(dict(rank=args.rank, checkpoint=checkpoint, packed_shape=list(weight.shape),
                          normalized_sha256=digest(stack["hc-normalized"][0]), serving=serving,
                          rows=rows, witness=witness), indent=2))
    if not all(serving.values()):
        raise SystemExit("isolated replay did not recover both frozen serving outputs")


if __name__ == "__main__":
    main()
