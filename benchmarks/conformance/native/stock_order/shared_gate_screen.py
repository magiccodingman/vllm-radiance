"""Screen a parallel stock-order packed shared gate/up projection."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

from projection import project_shared_gate
from wmma_stock_screen import eq, measure


def bits(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def read(root, arm, rank, device):
    key = f"ie022-{arm}-family-trace-{rank}-shared"
    record = json.loads((root / f"{key}.json").read_text())
    out = {}
    for name, meta in record["tensors"].items():
        raw = (root / f"{key}-{name}.bin").read_bytes()
        if meta["dtype"] != "torch.bfloat16" or sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("changed packed-gate capture")
        out[name] = torch.from_numpy(np.frombuffer(raw, dtype="<i2").copy()).reshape(meta["shape"]).view(torch.bfloat16).to(device)
    return record, out


def screen(captures, candidate_library):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    results = {}
    for rank in range(2):
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        arms = {}
        for arm in ("solo", "mixed"):
            meta, saved = read(captures, arm, rank, device)
            x, weight, row = saved["input"], saved["weight"], meta["row"]
            if meta["output_partition"] != [256, 256] or not 0 <= row < len(x):
                raise ValueError("invalid packed projection layout")
            def stock(value):
                return rocm_unquantized_gemm_impl(value, weight, None)
            def serial(value):
                return torch.cat([stock(part) for part in value.split(1)], dim=0)
            def candidate(value):
                return project_shared_gate(value, weight, candidate_library)
            batched = stock(x)
            oracle = serial(x)
            if not eq(oracle[row:row+1], saved["oracle"]):
                raise ValueError("offline stock serial oracle changed")
            stock_fidelity = eq(batched, saved["output"])
            got = candidate(x)
            reverse = torch.arange(len(x) - 1, -1, -1, device=device)
            sizes = {m: eq(candidate(x[:m]), oracle[:m]) for m in (1, 2, 31, 32, 33) if m <= len(x)}
            if len(x) == 1418:
                held = torch.stack([x[17], x[511], x[-1], -x[row]])
                sizes["held_out"] = eq(candidate(held), serial(held))
            matches = eq(got, oracle)
            permutation = eq(candidate(x[reverse])[reverse], got)
            data = dict(exact=matches, permutation=permutation, boundaries=sizes,
                        stock_fidelity=stock_fidelity, output_bytes=got.numel()*got.element_size(),
                        candidate_differing=int((got.view(torch.int16) != oracle.view(torch.int16)).sum()),
                        stock_differing=int((batched.view(torch.int16) != oracle.view(torch.int16)).sum()),
                        oracle_sha256=sha256(bits(oracle)).hexdigest())
            if matches and permutation and all(sizes.values()):
                calls = dict(candidate=lambda: candidate(x), serial=lambda: serial(x))
                if stock_fidelity:
                    calls["stock"] = lambda: stock(x)
                data["timing_ms"] = {key: measure(fn) for key, fn in calls.items()}
                data["median_ms"] = {key: statistics.median(value) for key, value in data["timing_ms"].items()}
            arms[arm] = data
        results[rank] = arms
    return results


def assess_captured_arithmetic(captures, *, device="cpu"):
    """Reuse sealed TP2 shared-expert operands on CPU or one isolated GPU."""
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import (
        exact_dot_rounds_to_bf16, partitioned_projection, round_fp64_to_bf16, warm_gpu_median_ms,
    )

    torch_device = torch.device(device)
    gpu = torch_device.type == "cuda"
    architecture = None
    midpoint = None
    interval_check = None
    if gpu:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        if torch.cuda.device_count() != 1:
            raise ValueError("shared-gate arithmetic expects one isolated device")
        architecture = torch.cuda.get_device_properties(0).gcnArchName
        if not architecture.startswith("gfx1201"):
            raise ValueError("unexpected shared-gate arithmetic hardware")
        from selective_fp64_device import reround, reround_masked, round_interval, verify_interval, verify_midpoint

        midpoint = verify_midpoint(torch_device)
        interval_check = verify_interval(torch_device)

    results = []
    for rank in (0, 1):
        for arm in ("solo", "mixed"):
            meta, saved = read(captures, arm, rank, torch_device)
            inputs, weight, row = saved["input"], saved["weight"], meta["row"]
            if (meta["output_partition"] != [256, 256] or not 0 <= row < len(inputs)
                    or tuple(weight.shape) != (512, 2048)
                    or inputs.shape != (1 if arm == "solo" else 1418, 2048)):
                raise ValueError("shared-gate capture descriptor changed")
            positions = [row]
            if arm == "mixed":
                positions += [i for i in range(17, 49) if i != row][:31]
            sampled = inputs[positions]
            fp64 = F.linear(sampled.cpu().double(), weight.cpu().double())
            previous_oracle = fp64.to(torch.bfloat16)
            oracle = round_fp64_to_bf16(fp64)
            saved_focal = saved["oracle"].cpu().reshape(1, -1)
            disputed_outputs = (saved_focal.view(torch.int16) != oracle[:1].view(torch.int16)).nonzero()[:, 1]
            exact_adjudication = [
                dict(output=int(column),
                     saved_stock_rounds_exactly=exact_dot_rounds_to_bf16(sampled[0], weight[column], saved_focal[0, column]),
                     fp64_rounds_exactly=exact_dot_rounds_to_bf16(sampled[0], weight[column], oracle[0, column]))
                for column in disputed_outputs
            ]
            _, selective = partitioned_projection(weight, temporary_limit=16 * 1024**2, gather_rows=512)
            stock_replay_exact = None
            if gpu:
                stock_replay = rocm_unquantized_gemm_impl(inputs, weight, None)
                stock_replay_exact = eq(stock_replay, saved["output"])
                _, fused = partitioned_projection(
                    weight, temporary_limit=16 * 1024**2, recompute=reround, direct=True,
                )
                _, fused_interval = partitioned_projection(
                    weight, temporary_limit=16 * 1024**2, recompute=reround, direct=True,
                    interval_round=round_interval,
                )
                _, static_interval = partitioned_projection(
                    weight, temporary_limit=16 * 1024**2, direct=True,
                    interval_round=round_interval, masked_recompute=reround_masked,
                )

            def changes(left, right):
                return int((left.cpu().contiguous().view(torch.int16) != right.cpu().contiguous().view(torch.int16)).sum())

            for size in ((1,) if arm == "solo" else (1, 4, 8, 32)):
                rows = sampled[:size]
                value, uncertain = selective(rows)
                reversed_value, _ = selective(rows.flip(0))
                timings = None
                if gpu:
                    timings = dict(stock=warm_gpu_median_ms(lambda: rocm_unquantized_gemm_impl(rows, weight, None)),
                                   selective=warm_gpu_median_ms(lambda: selective(rows)))
                fused_receipt = None
                if gpu:
                    fused_value, fused_uncertain = fused(rows)
                    fused_reversed, _ = fused(rows.flip(0))
                    fused_receipt = dict(
                        output_differences=changes(fused_value, oracle[:size]),
                        reverse_differences=changes(fused_reversed.flip(0), oracle[:size]),
                        explicit_reference_differences=changes(fused_value, value),
                        uncertain=fused_uncertain,
                        median_ms=warm_gpu_median_ms(lambda: fused(rows)),
                    )
                    interval_value, interval_uncertain = fused_interval(rows)
                    interval_reversed, _ = fused_interval(rows.flip(0))
                    fused_receipt["device_interval"] = dict(
                        output_differences=changes(interval_value, oracle[:size]),
                        reverse_differences=changes(interval_reversed.flip(0), oracle[:size]),
                        explicit_reference_differences=changes(interval_value, value),
                        uncertain=interval_uncertain,
                        median_ms=warm_gpu_median_ms(lambda: fused_interval(rows)),
                    )
                if gpu and arm == "mixed" and size == 32:
                    from verifier_projection_panel import assess_graph

                    def exact_apply(values):
                        operands = values.detach().cpu().double()
                        return round_fp64_to_bf16(F.linear(operands, weight.cpu().double())).to(values.device)

                    def static_apply(values):
                        return static_interval(values)[0]

                    static = static_apply(rows)
                    fused_receipt["static_graph"] = dict(
                        output_differences=changes(static, oracle[:size]),
                        median_ms=warm_gpu_median_ms(lambda: static_apply(rows)),
                        replay=assess_graph(rows, oracle[:size].to(rows.device), exact_apply, static_apply),
                    )
                results.append(dict(
                    rank=rank, arm=arm, size=size, source_rows=positions[:size],
                    fused=fused_receipt,
                    direct_rounding_differences=changes(previous_oracle[:size], oracle[:size]),
                    stock_replay_exact=stock_replay_exact, timings_ms=timings,
                    frozen_stock_differences=changes(saved["output"][positions[:size]], oracle[:size]),
                    stock_one_focal_differences=changes(saved_focal, oracle[:1]),
                    stock_one_exact_adjudication=exact_adjudication,
                    selective_differences=changes(value, oracle[:size]),
                    reversed_differences=changes(reversed_value.flip(0), oracle[:size]),
                    uncertain=uncertain, reference_sha256=sha256(bits(oracle[:size])).hexdigest(),
                    candidate_sha256=sha256(bits(value)).hexdigest(),
                ))
    return dict(device=device, architecture=architecture, authentic_tp2_operands=True,
                device_midpoint_bits=midpoint, device_interval_check=interval_check, cases=results)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--arithmetic-device":
        report = assess_captured_arithmetic(Path(sys.argv[2]), device="cuda")
    else:
        report = screen(*map(Path, sys.argv[1:]))
    print(json.dumps(report, indent=2))
