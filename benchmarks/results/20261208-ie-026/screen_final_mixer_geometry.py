"""Compare stock and exact final mixer down-projection on frozen focal operands."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from assess_grouped_hc_down_exact import private_bytes
from replay_qsa3_qkv import digest
from screen_prefill_projection_geometry import collate


LAYOUTS = ((32, 0), (64, 0), (64, 32), (66, 0), (66, 34), (72, 40))


def load_operands(capture, checkpoint, certificate, rank):
    cell = json.loads(certificate.read_text())["independent_arithmetic"][str(rank)]
    name = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(checkpoint / index[name], framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(name)
    frame = torch.load(BytesIO(private_bytes(capture / f"final-mixer-down-rank-{rank}-step-003.pt", 1024**2)),
                       map_location="cpu", weights_only=True)
    focal, exact = frame["normalized"], frame["lowrank"]
    for value, shape, expected in ((weight, (256, 8192), cell["weight_sha256"]),
                                   (focal, (32, 8192), cell["normalized_sha256"]),
                                   (exact, (32, 256), cell["reference_sha256"])):
        if value.shape != shape or value.dtype != torch.bfloat16 or digest(value) != expected:
            raise ValueError("final mixer witness failed authentication")
    if frame["weight_sha256"] != cell["weight_sha256"]:
        raise ValueError("live final mixer weight mismatched checkpoint")
    return focal, exact, weight, cell


def screen(focal, exact, weight, cell):
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.version.hip is None or torch.cuda.device_count() != 1:
        raise ValueError("requires an isolated ROCm device")
    focal, weight = focal.cuda(), weight.cuda()
    plans = {}
    for label, arithmetic in (("tiled", Arithmetic.EXACT_TILED), ("fused", Arithmetic.EXACT_FUSED)):
        descriptor = Descriptor(arithmetic, 256, 8192)
        if descriptor.workspace_bytes(32) > 16 * 1024**2:
            raise ValueError("final mixer comparison exceeded scratch budget")
        plans[label] = PreparedProjection(descriptor, weight, 32)
    result = []
    for rows, start in LAYOUTS:
        packed = collate(focal, rows, start)
        stock = lambda: rocm_unquantized_gemm_impl(packed, weight)
        stock_result = stock()[start:start + 32].cpu().contiguous()
        stock_sha = digest(stock_result)
        frozen_step = {(32, 0): "3", (66, 0): "6"}.get((rows, start))
        if frozen_step and stock_sha != cell["differences"][frozen_step]["stock_sha256"]:
            raise ValueError(f"native stock did not reproduce frozen M={rows}")
        comparisons = {}
        for label, plan in plans.items():
            operand = packed[start:start + 32]
            candidate = lambda: plan.run(operand)
            candidate_output = candidate().cpu()
            delta = int((candidate_output.view(torch.int16) != exact.view(torch.int16)).sum())
            payload = dict(differences_vs_exact=delta, rejected_words=int((~torch.isfinite(candidate_output)).sum()),
                           sha256=digest(candidate_output), workspace_bytes=plan.workspace_bytes)
            if delta == 0:
                measurements = {"stock": [], label: []}
                for name, operation in (("stock", stock), (label, candidate), (label, candidate), ("stock", stock)) * 3:
                    start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start_event.record()
                    for _ in range(20):
                        output = operation()
                    end_event.record()
                    end_event.synchronize()
                    sample = output[start:start + 32] if name == "stock" else output
                    expected = stock_sha if name == "stock" else cell["reference_sha256"]
                    if digest(sample.cpu()) != expected:
                        raise ValueError("timing changed a checked output")
                    measurements[name].append(50 * start_event.elapsed_time(end_event))
                payload.update(samples_us=measurements, median_us={name: median(v) for name, v in measurements.items()})
            comparisons[label] = payload
        result.append(dict(rows=rows, focal_start=start, frozen_stock_checked=frozen_step is not None,
                           stock_sha256=stock_sha,
                           stock_differences_vs_exact=int((stock_result.view(torch.int16) != exact.view(torch.int16)).sum()),
                           candidates=comparisons))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "checkpoint", "certificate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    operands = load_operands(args.capture, args.checkpoint, args.certificate, args.rank)
    print(json.dumps(dict(rank=args.rank, reference=operands[-1]["reference_sha256"],
                          layouts=None if args.verify_only else screen(*operands)), indent=2))
