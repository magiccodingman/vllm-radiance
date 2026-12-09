"""Replay native TP2 vocabulary GEMM on matching checkpoint-backed rows."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .diagnostic_contract import DiagnosticError


def select_capture(directory, rank, position):
    import torch

    matches = []
    for path in sorted(directory.glob(f"head-local-rank-{rank}-*.pt")):
        record = torch.load(path, map_location="cpu", weights_only=True)
        indices = [i for i, p in enumerate(record["positions"]) if p == position]
        if len(indices) > 1:
            raise DiagnosticError("a capture repeats the requested position")
        if indices:
            matches.append((path, record, record["span"][0] + indices[0]))
    if len(matches) != 1:
        raise DiagnosticError("expected exactly one head capture per rank and position")
    return matches[0]


def compare_captures(target, verifier, rank, positions):
    """Report observed pre-gather differences without running a new operator."""
    import torch

    observations = []
    for position in positions:
        _, left, i = select_capture(target, rank, position)
        _, right, j = select_capture(verifier, rank, position)
        if (left["history_sha256"] != right["history_sha256"]
                or left["vocab_start"] != right["vocab_start"]
                or left["vocab_end"] != right["vocab_end"]):
            raise DiagnosticError("head captures do not share history and vocabulary layout")
        tokens = [record["tokens"][row - record["span"][0]]
                  for record, row in ((left, i), (right, j))]
        if tokens[0] != tokens[1]:
            raise DiagnosticError("native ranks consumed different token IDs")
        count = left["vocab_end"] - left["vocab_start"]
        a, b = left["local_logits"][i, :count], right["local_logits"][j, :count]
        if a.shape != b.shape or a.numel() != count or count <= 0:
            raise DiagnosticError("captured vocabulary span is incomplete")
        delta = (a.float() - b.float()).abs()
        observations.append({
            "position": position, "identical_input": torch.equal(left["inputs"][i], right["inputs"][j]),
            "differing_elements": int(torch.count_nonzero(a != b)),
            "maximum_absolute": float(delta.max()),
            "batch_rows": [left["batch_rows"], right["batch_rows"]],
        })
    return observations


def replay(checkpoint, target, verifier, rank, position):
    import torch
    from safetensors import safe_open
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    started = perf_counter()
    a, b = select_capture(target, rank, position), select_capture(verifier, rank, position)
    left, right = a[1], b[1]
    keys = ("rank", "history_sha256", "head_dtype", "weight_dtype", "weight_shape",
            "weight_stride", "vocab_start", "vocab_end", "quant_method")
    if any(left[k] != right[k] for k in keys):
        raise DiagnosticError("head captures disagree on history or checkpoint shard geometry")
    if left["weight_dtype"] != "torch.bfloat16" or left["head_dtype"] not in (None, "None", "torch.bfloat16"):
        raise DiagnosticError("only the native BF16 head route is supported by this replay")
    if left["quant_method"] not in {"UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"}:
        raise DiagnosticError("unexpected quantized head")
    for _, record, row in (a, b):
        x, y = record["inputs"], record["local_logits"]
        if (
            x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16
            or tuple(x.stride()) != record["input_stride"]
            or tuple(y.stride()) != record["output_stride"]
            or not 0 <= row < len(x) == len(y) == record["batch_rows"]
        ):
            raise DiagnosticError("head capture does not preserve its original layout")
    if not torch.equal(left["inputs"][a[2]], right["inputs"][b[2]]):
        raise DiagnosticError("head inputs differ at the requested forced token")
    key = "lm_head.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as fp:
        weight = fp.get_slice(key)[left["vocab_start"]:left["vocab_end"], :]
    if weight.dtype != torch.bfloat16 or weight.shape[1] != left["weight_shape"][1]:
        raise DiagnosticError("checkpoint head does not match the capture")
    padded = left["weight_shape"][0] - len(weight)
    if padded < 0:
        raise DiagnosticError("checkpoint vocabulary exceeds recorded shard")
    if padded:
        weight = torch.nn.functional.pad(weight, (0, 0, 0, padded))
    weight = weight.contiguous().cuda()
    if tuple(weight.stride()) != left["weight_stride"]:
        raise DiagnosticError("checkpoint head weight stride differs")

    def different(x, y):
        return int(torch.count_nonzero(x != y))

    with torch.inference_mode():
        x, y = left["inputs"].cuda(), right["inputs"].cuda()
        i, j = a[2], b[2]
        stock_x = rocm_unquantized_gemm_impl(x, weight)[i]
        stock_y = rocm_unquantized_gemm_impl(y, weight)[j]
        single_x = torch.nn.functional.linear(x[i:i + 1], weight)[0]
        single_y = torch.nn.functional.linear(y[j:j + 1], weight)[0]
        invariant_x = linear_batch_invariant(x, weight)[i]
        invariant_y = linear_batch_invariant(y, weight)[j]
        n_vocab = left["vocab_end"] - left["vocab_start"]
        result = {
            "rank": rank, "position": position, "rows": [len(x), len(y)],
            "history_sha256": left["history_sha256"],
            "source_sha256": [hashlib.sha256(item[0].read_bytes()).hexdigest() for item in (a,b)],
            "stock_vs_capture": [
                different(stock_x[:n_vocab], left["local_logits"][i, :n_vocab].cuda()),
                different(stock_y[:n_vocab], right["local_logits"][j, :n_vocab].cuda()),
            ],
            "stock_geometry_differences": different(stock_x[:n_vocab], stock_y[:n_vocab]),
            "single_row_differences": different(single_x[:n_vocab], single_y[:n_vocab]),
            "invariant_differences": different(invariant_x[:n_vocab], invariant_y[:n_vocab]),
            "single_row_target_changes": different(single_x[:n_vocab], stock_x[:n_vocab]),
            "invariant_target_changes": different(invariant_x[:n_vocab], stock_x[:n_vocab]),
            "elapsed_seconds": perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "target", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rank", required=True, type=int)
    parser.add_argument("--position", required=True, type=int)
    args = parser.parse_args()
    result = replay(args.checkpoint, args.target, args.verifier, args.rank, args.position)
    print(json.dumps(result, indent=2))
    if any(result["stock_vs_capture"]):
        raise DiagnosticError("stock replay did not reproduce the captured rank-local projection")


if __name__ == "__main__":
    main()
