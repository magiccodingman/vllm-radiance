"""Screen packaged exact BF16 primitives against the sealed held-out references."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch

from assess_grouped_hc_down_exact import private_bytes, tensors
from assess_grouped_moe_branches import select
from assess_grouped_shared_exact import checkpoint_weight, matrix, verify_focal
from bf16_experimental_backend import PreparedProjection
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, CertifiedArithmetic, Descriptor
from replay_qwen4_hc_projection import digest, load_weight
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl


def from_words(words, device):
    return torch.from_numpy(words.copy()).view(torch.bfloat16).to(device)


def timed(function, device):
    samples = []
    for _ in range(5):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        function()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return samples


def screen(name, operand, packed_weight, exact_weight, reference, policies, device):
    inputs = from_words(operand, device)
    reference_hash = sha256(reference).hexdigest()
    stock = packed_weight.to(device)
    stock_fn = lambda: rocm_unquantized_gemm_impl(inputs, stock, None)
    stock_fn()
    stock_times = timed(stock_fn, device)
    controls = []
    for policy in policies:
        out, inner = exact_weight.shape
        descriptor = Descriptor(policy, out, inner)
        plan = PreparedProjection(descriptor, exact_weight.to(device).contiguous(), inputs.shape[0])
        exact = plan.run(inputs)
        first_match = digest(exact) == reference_hash
        samples = timed(lambda: plan.run(inputs), device) if first_match else []
        controls.append(dict(policy=policy.value, exact=first_match and digest(plan.output) == reference_hash,
                             output_sha256=digest(plan.output), workspace_bytes=plan.workspace_bytes,
                             milliseconds=samples, median_ms=median(samples) if samples else None))
    return dict(site=name, shape=[*inputs.shape, exact_weight.shape[0]], stock_output_width=stock.shape[0],
                stock_ms=stock_times, stock_median_ms=median(stock_times), candidates=controls)


def main(hc, shared, model):
    results = []
    hc_weight, _ = load_weight(model)
    for rank in (0, 1):
        device = torch.device("cuda", rank)
        with torch.cuda.device(device), torch.inference_mode():
            lhs, _, _ = tensors(hc / "capture", rank, 100, 128, 0, digest(hc_weight))
            exact = private_bytes(hc / "causal-plan/low-rank.raw", 65536, size=65536)
            if sha256(exact).hexdigest() != "41e937353dd09a55851f5f0ba2183302126a263fb2f976d5cd176f23cf96298e":
                raise ValueError("HC exact reference drift")
            hc_panel = screen("hc-down", lhs, hc_weight, hc_weight[:256], exact,
                              (Arithmetic.EXACT_TILED, Arithmetic.EXACT_FUSED), device)
            capture = shared / "capture"
            lines = [json.loads(line) for line in (capture / f"layer0-moe-rank-{rank}.jsonl").read_text().splitlines()]
            wave = select(lines, rank, 100, 128, 0)
            projection, = [row for row in wave if row["stage"] == "shared-gate_up_proj"]
            weight = checkpoint_weight(model, rank)
            manifest = json.loads(private_bytes(shared / f"shared-plan/rank{rank}.json", 4096))
            if digest(weight) != projection["weight_sha256"] or digest(weight) != manifest["weight_sha256"]:
                raise ValueError("shared checkpoint reference drift")
            lhs = matrix(capture, projection["operand"], rank, 0, "input", 128, 2048)
            verify_focal(wave[0]["history"], lhs)
            exact = private_bytes(shared / f"shared-plan/rank{rank}.raw", 131072, size=131072)
            if sha256(exact).hexdigest() != manifest["exact_sha256"]:
                raise ValueError("shared exact reference drift")
            shared_panel = screen("shared-gate-up", lhs, weight, weight, exact,
                                  (CertifiedArithmetic.STAGED, Arithmetic.EXACT_FUSED), device)
            results.append(dict(rank=rank, device=torch.cuda.get_device_name(device),
                                panels=[hc_panel, shared_panel]))
    print(json.dumps(dict(scope="isolated M128 GPU-event timings, no serving or TP collective",
                          ranks=results), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hc", "shared", "model"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.hc, args.shared, args.model)
