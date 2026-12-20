"""Screen row-stable GemmaRMSNorm candidates on retained Qwen3.8 operands."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from vllm import ir
import vllm.kernels  # Register the installed IR kernel implementations.


def words(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def reference(x, residual, weight, eps, dtype):
    accumulated = x.to(dtype) + residual.to(dtype)
    scale = (accumulated.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (accumulated * scale * (1 + weight.to(dtype))).to(x.dtype), accumulated.to(x.dtype)


@triton.jit
def fixed_row_kernel(x, residual, weight, out, added, eps: tl.constexpr,
                     width: tl.constexpr, block: tl.constexpr, use_double: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, block)
    mask = columns < width
    offsets = row * width + columns
    dtype = tl.float64 if use_double else tl.float32
    total = (tl.load(x + offsets, mask, other=0).to(dtype)
             + tl.load(residual + offsets, mask, other=0).to(dtype))
    gain = 1.0 + tl.load(weight + columns, mask, other=0).to(dtype)
    scale = tl.rsqrt(tl.sum(total * total, axis=0) / width + eps)
    tl.store(out + offsets, total * scale * gain, mask)
    tl.store(added + offsets, total, mask)


def fixed_row(x, residual, weight, eps, use_double):
    out, added = torch.empty_like(x), torch.empty_like(x)
    fixed_row_kernel[(x.shape[0],)](
        x, residual, weight, out, added, eps, x.shape[1],
        triton.next_power_of_2(x.shape[1]), use_double, num_warps=4,
    )
    return out, added


def paired_timing(operations, left, right):
    """Time warmed operations with preselected operands and alternating order."""
    samples = {name: [] for name in operations}
    for operation in operations.values():
        for _ in range(16):
            operation(left, right)
    torch.cuda.synchronize()
    names = list(operations)
    for trial in range(9):
        order = names[trial % len(names):] + names[:trial % len(names)]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            operation = operations[name]
            start.record()
            for _ in range(96):
                operation(left, right)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 96)
    return {name: {"median_us": median(values), "samples_us": values}
            for name, values in samples.items()}


def load_capture(root, role, position, layer, rank):
    import stat

    path = root / "capture" / role / f"norm{position}-l{layer}-rank{rank}.pt"
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or not 0 < info.st_size <= 1024**2:
        raise ValueError("invalid private normalization capture")
    return torch.load(path, map_location="cpu", weights_only=True)


def replay(root, timing=False, position=17, layer=14, *, combined_capture=False, resolve_rounding=False):
    results = []
    for rank in (0, 1):
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1201":
            raise ValueError("expected physical gfx1201 rank")
        records = [
            load_capture(root if combined_capture else root.with_name(f"{root.name}-{role}"),
                         role, position, layer, rank)
            for role in ("control", "mtp")
        ]
        control, verifier = records
        packet = verifier["packet"]
        if (
            (control["rank"], control["role"], control["packet"]) != (rank, "control", [position])
            or (verifier["rank"], verifier["role"]) != (rank, "mtp")
            or len(packet) != 4
            or packet != list(range(packet[0], packet[0] + 4))
            or position not in packet
        ):
            raise ValueError("wrong committed normalization witness")
        focal_row = packet.index(position)
        a, b = [row["operands"] for row in records]
        eps = records[0]["eps"]
        if eps != records[1]["eps"] or any(words(a[key][0], b[key][focal_row])
                                           for key in ("hidden", "residual", "added"))                 or words(a["weight"], b["weight"]):
            raise ValueError("unmatched retained focal operands")
        x, residual, weight = [b[k].to(device) for k in ("hidden", "residual", "weight")]
        serial, grouped = a["normalized"][0], b["normalized"][focal_row]

        def stock(left, right):
            # This is the installed GemmaRMSNorm.forward_native residual path.
            return ir.ops.fused_add_rms_norm(left, right, weight.float() + 1.0, eps)

        def native_fp32(left, right):
            return reference(left, right, weight, eps, torch.float32)

        def native_fp64(left, right):
            return reference(left, right, weight, eps, torch.float64)

        def rounded_reference(left, right):
            accumulated = left.float() + right.float()
            round_residual = accumulated.to(left.dtype)
            normalized = ir.ops.rms_norm(round_residual, weight.float() + 1, eps)
            return normalized, round_residual

        focal_slice = slice(focal_row, focal_row + 1)
        if (
            words(stock(x[focal_slice], residual[focal_slice])[0][0].cpu(), serial)
            or words(stock(x, residual)[0][focal_row].cpu(), grouped)
        ):
            raise ValueError("stock reconstruction failed")
        by_candidate = {}
        for name, operation in (
            ("stock", stock), ("explicit_fp32", native_fp32),
            ("explicit_fp64", native_fp64),
            ("fixed_row_fp32", lambda left, right: fixed_row(left, right, weight, eps, False)),
            ("fixed_row_fp64", lambda left, right: fixed_row(left, right, weight, eps, True)),
            ("rounded_residual_negative", rounded_reference),
        ):
            cases = []
            relocated = [i for i in range(4) if i != focal_row] + [focal_row]
            for order in ([focal_row], [0, 1, 2, 3], relocated, [3, 2, 0, 1, 1, 2, 3, 0]):
                focal = order.index(focal_row)
                out, added = operation(x[order], residual[order])
                expected, expected_added = reference(
                    x[order].cpu(), residual[order].cpu(), weight.cpu(), eps, torch.float64
                )
                cases.append(dict(
                    rows=len(order), focal=focal,
                    focal_vs_serial=words(out[focal].cpu(), serial),
                    panel_vs_fp64=words(out.cpu(), expected),
                    residual_vs_fp64=words(added.cpu(), expected_added),
                ))
            by_candidate[name] = cases
        result = dict(rank=rank, candidates=by_candidate)
        if resolve_rounding:
            from rmsnorm_reference import norm_word_distances

            def compare_rounding(order):
                left, right = x[order], residual[order]
                actual = fixed_row(left, right, weight, eps, True)[0].cpu()
                rounded = reference(left.cpu(), right.cpu(), weight.cpu(), eps, torch.float64)[0]
                decisions = []
                for row in range(len(order)):
                    indices = (actual[row].view(torch.int16) != rounded[row].view(torch.int16)).nonzero().flatten().tolist()
                    if not indices:
                        continue
                    if len(indices) > 16:
                        raise ValueError("normalization differences exceeded midpoint investigation bound")
                    values = {i: (actual[row, i], rounded[row, i]) for i in indices}
                    distances = norm_word_distances(left[row].cpu(), right[row].cpu(),
                                                    weight.cpu(), eps, values)
                    for i, (gpu_distance, cpu_distance) in distances.items():
                        decisions.append(dict(
                            row=row, column=i,
                            gpu_word=int(actual[row, i].view(torch.int16)) & 0xffff,
                            cpu_cast_word=int(rounded[row, i].view(torch.int16)) & 0xffff,
                            stock_serial_word=int(serial[i].view(torch.int16)) & 0xffff if order[row] == focal_row else None,
                            stock_verifier_word=int(b["normalized"][order[row], i].view(torch.int16)) & 0xffff,
                            gpu_distance=str(gpu_distance), cpu_distance=str(cpu_distance),
                            nearer="gpu" if gpu_distance < cpu_distance else "cpu" if cpu_distance < gpu_distance else "tie",
                        ))
                return dict(rows=len(order), decisions=decisions)

            result["rounding"] = [compare_rounding(order) for order in (
                [focal_row], [0, 1, 2, 3], relocated, [3, 2, 0, 1, 1, 2, 3, 0]
            )]
        if timing:
            operations = {
                "stock": stock,
                "explicit_fp64": native_fp64,
                "fixed_row_fp64": lambda left, right: fixed_row(left, right, weight, eps, True),
            }
            result["operation_timing"] = {
                str(n): paired_timing(operations, x[order], residual[order])
                for n, order in ((1, [focal_row]), (4, [0, 1, 2, 3]), (8, [0, 1, 2, 3] * 2))
            }
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--position", type=int, default=17)
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--combined-capture", action="store_true")
    parser.add_argument("--resolve-rounding", action="store_true")
    with torch.inference_mode():
        print(json.dumps(replay(**vars(parser.parse_args())), indent=2))
