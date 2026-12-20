"""Replay checkpoint-bound QKVZ with the original native packed inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch

from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection


PACKED = {2718: 1294, 2725: 1301}
PANELS = {0: (107, 108, 109, 236), 1: (108, 109, 111, 237)}
PREFIX = "model.language_model.layers.{layer}.linear_attn."
SECTIONS = (
    ("in_proj_qkv", 0, 2048),
    ("in_proj_qkv", 2048, 2048),
    ("in_proj_qkv", 4096, 4096),
    ("in_proj_z", 0, 4096),
)


def sha(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy()).hexdigest()


def checkpoint_weight(checkpoint, rank, layer, sections=SECTIONS):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    rows = []
    for tensor, start, width in sections:
        key = PREFIX.format(layer=layer) + tensor + ".weight"
        with (checkpoint / index[key]).open("rb") as stream:
            header_length, = struct.unpack("<Q", stream.read(8))
            if header_length > 32 * 1024**2:
                raise ValueError("checkpoint header exceeds reader cap")
            header = json.loads(stream.read(header_length))[key]
            if header["dtype"] != "BF16" or header["shape"][1] != 2048:
                raise ValueError("unexpected checkpoint projection descriptor")
            offset = (start + rank * width // 2) * 4096
            stream.seek(8 + header_length + header["data_offsets"][0] + offset)
            payload = bytearray(stream.read(width // 2 * 4096))
        if len(payload) != width // 2 * 4096:
            raise ValueError("truncated projection shard")
        rows.append(torch.frombuffer(payload, dtype=torch.bfloat16).reshape(-1, 2048))
    return torch.cat(rows)


def differing(left, right):
    return int(torch.count_nonzero(left.view(torch.uint16) != right.view(torch.uint16)))


def replay(checkpoint, captures, rank, profile, layer, native):
    weight_cpu = checkpoint_weight(checkpoint, rank, layer)
    receipts = [json.loads(line) for line in (captures / f"qkvz-layer{layer}-rank{rank}.jsonl").read_text().splitlines()]
    if [row["packed"] for row in receipts] != list(PACKED):
        raise ValueError("missing QKVZ placement receipts")
    frames = {}
    for row in receipts:
        m = row["packed"]
        if row["rank"] != rank or sha(weight_cpu) != row["weight_sha256"]:
            raise ValueError("QKVZ weight or rank does not match live receipt")
        frame = torch.load(captures / f"qkvz-private-rank{rank}-m{m}.pt", map_location="cpu", weights_only=True)
        packed, stock = frame["packed_input"], frame["focal_stock"]
        if (packed.shape != (m, 2048) or stock.shape != (1424, 6144)
                or sha(packed[PACKED[m]:]) != row["logical_input_sha256"]
                or any(t.dtype != torch.bfloat16 for t in (packed, stock))):
            raise ValueError("invalid private projection capture")
        parts={name:[sha(piece) for piece in stock[:,lo:hi]]
               for name,lo,hi in (("qkv",0,4096),("z",4096,6144))}
        if parts!=row["parts"]:
            raise ValueError("full focal output does not match retained proof")
        frames[m] = packed,stock,row
    m0,m1=PACKED
    a,b=(frame[1] for frame in frames.values())
    differing_rows=torch.any(a.view(torch.int16)!=b.view(torch.int16),dim=1).nonzero().flatten().tolist()
    if layer==2:
        panels=list(PANELS[rank])
    else:
        stable=set(range(len(a)))-set(differing_rows)
        panels=sorted(set(differing_rows)|{min(stable),max(stable)})
    if len(panels)>128:
        raise ValueError("affected row panel exceeds this diagnostic limit")
    selected=[packed[[PACKED[m]+i for i in panels]] for m,(packed,_,_) in frames.items()]
    if differing(*selected):
        raise ValueError("paired focal operands are unequal")
    oracle, _ = certify_tiled_fp64_bf16_projection(selected[0],weight_cpu)
    cells={}
    for m,(packed,stock,row) in frames.items():
        stats={"reference_vs_native":differing(oracle,stock[panels])}
        if native:
            from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

            torch.cuda.set_device(rank)
            stride = tuple(row["descriptor"]["weight_stride"])
            weight = torch.empty_strided(weight_cpu.shape, stride, device="cuda", dtype=weight_cpu.dtype)
            weight.copy_(weight_cpu)
            gpu_input = packed.cuda()
            actual = rocm_unquantized_gemm_impl(gpu_input, weight, None)[PACKED[m]:].cpu()
            stats["packed_differing_words"]=differing(actual,stock)
            if stats["packed_differing_words"]:
                raise ValueError(f"native replay failed for rank {rank} M{m}: {stats}")
            single=torch.cat([rocm_unquantized_gemm_impl(x.cuda(), weight, None).cpu()
                              for x in selected[0].split(1)])
            stats["m1_vs_reference"]=differing(single,oracle)
            if profile and rank==0:
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as trace:
                    traced=rocm_unquantized_gemm_impl(gpu_input,weight,None)
                    torch.cuda.synchronize()
                if differing(traced[PACKED[m]:].cpu(),actual):
                    raise ValueError("profiling changed native replay")
                stats["observed_device_kernels"]=sorted({event.name for event in trace.events()
                                                         if event.device_type==torch.autograd.DeviceType.CUDA})
        cells[m]=stats
    return dict(layer=layer,rank=rank,weight_sha256=sha(weight_cpu),
                stock_differing_rows=differing_rows,reference_panel_offsets=panels,cells=cells)


def replay_matched_focal(checkpoint, captures, rank, *, certified_tiled=False, layer=2):
    """Replay A12 packed QKVZ, independently check a stratified disputed panel."""
    from verify_layer0_moe_operands import MATCHED, verify_operand
    from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    root = captures / "observations"
    receipt_path = root / f"layer{layer}-gdn-weight-qkvz-rank-{rank}.json"
    if receipt_path.is_symlink() or receipt_path.stat().st_mode & 0o077 or receipt_path.stat().st_size > 8192:
        raise ValueError("QKVZ weight receipt has invalid custody")
    receipt = json.loads(receipt_path.read_bytes())
    weight_cpu = checkpoint_weight(checkpoint, rank, layer=layer)
    if (receipt["rank"] != rank or receipt["layer"] != layer or receipt["stage"] != "qkvz"
            or receipt["dtype"] != "torch.bfloat16" or receipt["shape"] != list(weight_cpu.shape)
            or receipt["sha256"] != sha(weight_cpu)
            or receipt["stride"] not in ([2048, 1], [1, 6144])):
        raise ValueError("QKVZ loaded checkpoint does not match the bounded receipt")
    groups = []
    path = root / f"layer{layer}-mixed-gdn-rank-{rank}.jsonl"
    if path.stat().st_size > 512 * 1024:
        raise ValueError("oversized QKVZ history receipt")
    for event in map(json.loads, path.read_text().splitlines()):
        if event["stage"] == "input":
            groups.append({})
        if event["stage"] in ("input", "qkvz"):
            if not groups or event["stage"] in groups[-1] or event["rank"] != rank:
                raise ValueError("QKVZ trace event order or owner changed")
            groups[-1][event["stage"]] = event
    if len(groups) != 6:
        raise ValueError("missing matched QKVZ executions")
    torch.cuda.set_device(rank)
    weight = torch.empty_strided(weight_cpu.shape, receipt["stride"], device="cuda", dtype=torch.bfloat16)
    weight.copy_(weight_cpu)
    baseline = focal_input = None
    masks = {}
    reports = []
    candidate_inputs = {}
    expected_blocks = [(start, min(start + 64, 2164)) for start in range(0, 2164, 64)]
    matched = MATCHED
    if layer == 4:
        geometry = tuple(group["input"]["rows"] for group in groups)
        if geometry[:3] != (2164,) * 3 or geometry[3] not in (2164, 2168, 2292) or geometry[4:] != (2292, 2292):
            raise ValueError("unexpected layer-four QKVZ panel")
        if geometry[3] == 2292:
            matched = tuple(range(6))
    if layer in (5, 6, 8, 9, 10, 12):
        from assess_layer5_staged_live import SCHEDULE

        if tuple(group["input"]["rows"] for group in groups) != tuple(rows for rows, _ in SCHEDULE):
            raise ValueError("unexpected late-layer QKVZ panel")
        matched = tuple(range(len(SCHEDULE)))
    for sample in matched:
        input_record, stock = (groups[sample][stage] for stage in ("input", "qkvz"))
        verified = verify_operand(captures, rank, sample, input_record, prefix=f"layer{layer}-gdn")
        rows = 2164 if sample < 3 else 2292
        if layer in (5, 6, 8, 9, 10, 12):
            rows = SCHEDULE[sample][0]
        start = verified["focal_start"]
        if (verified["shape"] != [rows, 2048] or stock["rows"] != rows
                or stock["dtype"] != "torch.bfloat16" or stock["row_shape"] != [6144]
                or [(b["start"], b["stop"]) for b in stock["history"]] != expected_blocks):
            raise ValueError("QKVZ replay geometry or output coverage differs")
        source = root / input_record["operand"]["file"]
        cpu = torch.frombuffer(bytearray(source.read_bytes()), dtype=torch.bfloat16).reshape(rows, 2048)
        inputs = cpu[start:start + 2164].view(torch.uint16)
        output = rocm_unquantized_gemm_impl(cpu.cuda(), weight, None)[start:start + 2164].cpu().contiguous()
        for block in stock["history"]:
            if sha(output[block["start"]:block["stop"]]) != block["sha256"]:
                raise ValueError(f"QKVZ checkpoint replay differs from frozen stock at sample {sample}")
        reports.append({"sample": sample, "rows": rows, "focal_start": start, "exact_stock_replay": True})
        if layer in (5, 6, 8, 9, 10, 12) and rows == 2168:
            continue  # Replay the short-peer stock control without asserting equal focal inputs.
        words = output.view(torch.int16)
        if baseline is None:
            baseline, focal_input = words, inputs
        elif not torch.equal(inputs, focal_input):
            raise ValueError("matched QKVZ logical inputs differ")
        if rows in masks and not torch.equal(masks[rows], words):
            raise ValueError("QKVZ output fails within-geometry repeatability")
        masks[rows] = words
        if certified_tiled and rows not in candidate_inputs:
            candidate_inputs[rows] = (cpu, start)
    mixed = masks[2292]
    coordinates = (baseline != mixed).nonzero()
    count = len(coordinates)
    if not count:
        raise ValueError("QKVZ replay did not reproduce the observed stock divergence")
    rhs = weight_cpu.view(torch.uint16)
    agreements = {"solo": 0, "mixed": 0, "neither": 0}
    exact_panel = {}
    sample = coordinates[::max(1, (count + 127) // 128)]
    section_counts = {}
    if layer in (5, 6, 8, 9, 10, 12):
        # Q/K/V/Z are contiguous rank-local sections of the checkpoint shard.
        splits = (0, 1024, 2048, 4096, 6144)
        panels = []
        channel = coordinates[:, 1]
        for name, left, right in zip(("q", "k", "v", "z"), splits[:-1], splits[1:], strict=True):
            part = coordinates[(channel >= left) & (channel < right)]
            section_counts[name] = len(part)
            panels.append(part[::max(1, (len(part) + 31) // 32)])
        sample = torch.cat(panels)
    for row, col in sample.tolist():
        exact = exact_dot_bf16(focal_input[row].tolist(), rhs[col].tolist())
        exact_panel[row, col] = exact
        key = "solo" if int(baseline[row, col]) & 65535 == exact else (
            "mixed" if int(mixed[row, col]) & 65535 == exact else "neither")
        agreements[key] += 1
    result = {"layer": layer, "rank": rank, "weight_sha256": receipt["sha256"], "observations": reports,
              "disputed_coordinates": count, "independent_disputed_panel": agreements}
    if layer in (5, 6, 8, 9, 10, 12):
        result["disputed_coordinates_by_section"] = section_counts
        result["disputed_focal_rows"] = int(torch.count_nonzero(torch.any(baseline != mixed, dim=1)))
    if certified_tiled:
        for i in range(64):
            row, col = i * 31, (i * 127 + 17) % weight_cpu.shape[0]
            if baseline[row, col] == mixed[row, col]:
                exact_panel[row, col] = exact_dot_bf16(focal_input[row].tolist(), rhs[col].tolist())
        result["certified_tiled"] = screen_certified_tiled(candidate_inputs, weight, exact_panel)
    return result


def screen_certified_tiled(inputs, weight, exact_panel):
    """Evaluate exact logical invariance without enlarging the installed 512-row cap."""
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    slab_rows = 512
    width, inner = weight.shape
    shapes = {len(part) for batch, _ in inputs.values() for part in batch.split(slab_rows)}
    descriptors = {rows: Descriptor(CertifiedArithmetic.STAGED, width, inner,
                                    fallback_capacity=rows * width // 8) for rows in shapes}
    planned_bytes = sum(desc.workspace_bytes(rows) for rows, desc in descriptors.items())
    if planned_bytes > 256 * 1024**2:
        raise ValueError("bounded QKVZ candidate exceeds pre-allocation workspace")
    certified_weight = weight.contiguous()
    plans = {rows: PreparedProjection(desc, certified_weight, rows) for rows, desc in descriptors.items()}
    full = {}
    comparisons = {}
    for rows, (cpu, offset) in inputs.items():
        pack = cpu.to(weight.device)
        output = torch.empty((rows, width), device=weight.device, dtype=torch.bfloat16)
        for start in range(0, rows, slab_rows):
            stop = min(start + slab_rows, rows)
            result = plans[stop - start].run(pack[start:stop])
            if not torch.isfinite(result).all().item():
                raise ValueError("QKVZ certificate rejected at least one packed output")
            output[start:stop].copy_(result)
        focal = output[offset:offset + 2164].cpu().view(torch.int16).contiguous()
        full[rows] = focal
        comparisons[rows] = sum((int(focal[row, col]) & 65535) != word
                                for (row, col), word in exact_panel.items())
    return {"max_rows_per_tile": slab_rows, "planned_workspace_bytes": planned_bytes,
            "focal_sha256": {rows: sha(out) for rows, out in full.items()},
            "exact_cross_shape": torch.equal(full[2164], full[2292]),
            "independent_checked_words": len(exact_panel), "independent_mismatches": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--layer", type=int, choices=(2, 4, 5, 6, 8, 9, 10, 12), default=2)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--matched-focal", action="store_true")
    parser.add_argument("--certified-tiled", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.layer in (5, 6, 8, 9, 10, 12) and not args.matched_focal:
        parser.error("late-layer replay uses the matched focal capture")
    if args.certified_tiled and not args.matched_focal:
        parser.error("--certified-tiled requires --matched-focal")
    if args.matched_focal:
        if args.profile or not args.native:
            parser.error("--matched-focal requires --native with no profiler")
        result = {rank: replay_matched_focal(args.checkpoint, args.captures, rank,
                                             certified_tiled=args.certified_tiled, layer=args.layer) for rank in (0, 1)}
    else:
        result = {rank: replay(args.checkpoint, args.captures, rank, args.profile, args.layer, args.native)
                  for rank in (0, 1)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
