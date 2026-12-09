"""Replay authenticated GDN rank-local inputs with controlled diagnostic peers."""
import json
import os
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_r9700_lab.linear_policy_evidence import (
    partitioned_projection, round_fp64_to_bf16, warm_gpu_median_ms,
)
from reference_layer5 import projection_weights
from selective_fp64_device import reround_masked, round_interval, sum_partitions
from verifier_projection_panel import assess_graph


def bits(x):
    return x.detach().cpu().contiguous().view(torch.int16)


def screen(model, captures, receipt):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1:
        raise ValueError("expected one isolated physical GPU")
    architecture = torch.cuda.get_device_properties(0).gcnArchName
    if not architecture.startswith("gfx1201"):
        raise ValueError("unexpected diagnostic GPU")
    reports = []
    for rank, row, weight, frozen in load_gdn_witness(model, captures, receipt):
        saved = bits(frozen["solo"])
        stock = lambda x: rocm_unquantized_gemm_impl(x, weight, None)
        isolated = bits(stock(row[None])).flatten()
        oracle_difference = torch.where(isolated != saved)[0].tolist()
        stock_receipt = dict(
            frozen_exact=not oracle_difference,
            differing_outputs=oracle_difference,
            isolated_sha256=sha256(isolated.numpy().tobytes()).hexdigest(),
            frozen_sha256=sha256(saved.numpy().tobytes()).hexdigest(),
        )
        peers = torch.stack([row] + [(-1 if i % 2 else 1) * row.roll(i) for i in range(1, 32)])
        cells = screen_operator(weight, peers, stock, sizes=(1, 4, 8, 32))
        reports.append(dict(rank=rank, isolated_stock_m1=stock_receipt, cells=cells))
    return dict(architecture=architecture, operand_scope="one authentic row and controlled peers",
                reports=reports)


def load_gdn_witness(model, captures, receipt):
    """Yield rank-local operands after checking their frozen fingerprints."""
    _, data = projection_weights(model)
    if data.shape != (2048, 4096):
        raise ValueError("unexpected GDN weight shape")
    evidence = json.loads(receipt.read_text())["reports"]
    for rank, frozen in enumerate(evidence):
        prefix = "layer5-{}-candidate0-trace-projection-{}-" + str(rank) + ".bin"
        raw = (captures / prefix.format("solo", "input")).read_bytes()
        mixed = (captures / prefix.format("mixed", "input")).read_bytes()
        shard = np.ascontiguousarray(data[:, rank * 2048:(rank + 1) * 2048])
        if (len(raw) != 4096 or raw != mixed or frozen["rank"] != rank
                or sha256(raw).hexdigest() != frozen["input_sha256"]
                or sha256(shard.tobytes()).hexdigest() != frozen["weight_sha256"]):
            raise ValueError("GDN rank-local custody failed")
        row = torch.from_numpy(np.frombuffer(raw, dtype="<i2").copy()).view(torch.bfloat16).cuda()
        weight = torch.from_numpy(shard.view(np.int16)).view(torch.bfloat16).cuda()
        saved = {
            arm: torch.from_numpy(np.fromfile(captures / prefix.format(arm, "local"), dtype="<i2")).view(torch.bfloat16)
            for arm in ("solo", "mixed")
        }
        yield rank, row, weight, saved


def screen_operator(weight, peers, stock, *, sizes):
    reference_weight = weight.cpu().double()
    _, selective = partitioned_projection(
        weight, direct=True, interval_round=round_interval, masked_recompute=reround_masked,
        weight_limit=64 * 1024**2,
    )

    def exact(x):
        return round_fp64_to_bf16(x.cpu().double() @ reference_weight.T).to(x.device)

    def candidate(x):
        return selective(x)[0]

    variants = {}
    if os.getenv("RADIANCE_DIAGNOSTIC_FUSED_SUM") == "1":
        variants["fp32_inputs"] = (False, None)
    if os.getenv("RADIANCE_DIAGNOSTIC_BF16_PRODUCTS") == "1":
        from bf16_partials_device import partial_products

        left = torch.zeros((1, 16, 16), device=weight.device, dtype=torch.bfloat16)
        left[:, :, :5] = torch.tensor([1, 2**-8, 2**12, 1, -(2**12)],
                                       device=weight.device, dtype=torch.bfloat16)
        right = torch.ones_like(left)
        variants["torch_bf16"] = (True, None)
        variants["triton_bf16"] = (True, partial_products)
        for name in ("torch_bf16", "triton_bf16"):
            product = variants[name][1]
            result = product(left, right) if product else torch.bmm(left, right, out_dtype=torch.float32)
            if result.dtype != torch.float32 or not bool((result == 2 + 2**-8).all()):
                raise ValueError(f"{name} FP32 partial-product control failed")
    variants = {
        name: partitioned_projection(
            weight, direct=True, interval_round=round_interval, masked_recompute=reround_masked,
            weight_limit=64 * 1024**2, sum_partials=sum_partitions, bf16_products=bf16,
            partial_product=product,
        )[1]
        for name, (bf16, product) in variants.items()
    }

    cells = []
    for size in sizes:
        rows = peers[:size]
        oracle = exact(rows)
        differences = int((bits(candidate(rows)) != bits(oracle)).sum())
        reverse = int((bits(candidate(rows.flip(0)).flip(0)) != bits(oracle)).sum())
        graph = assess_graph(rows, oracle, exact, candidate) if size >= 8 else None
        stages = measure_stages(selective, rows, oracle) if size == sizes[-1] else None
        receipts = {}
        for name, operation in variants.items():
            def apply_variant(values):
                return operation(values)[0]

            receipts[name] = dict(
                differences=int((bits(apply_variant(rows)) != bits(oracle)).sum()),
                reverse_differences=int((bits(apply_variant(rows.flip(0)).flip(0)) != bits(oracle)).sum()),
                graph=assess_graph(rows, oracle, exact, apply_variant) if size >= 8 else None,
                stage_ms=measure_stages(operation, rows, oracle) if size == sizes[-1] else None,
            )
        if variants:
            timings = measure_variants(variants, rows)
            for name, receipt in receipts.items():
                receipt["candidate_ms"] = timings[name]
        cells.append(dict(size=size, differences=differences, reverse_differences=reverse,
                          graph=graph, stage_ms=stages, partial_product_variants=receipts, isolated_stock_ms=warm_gpu_median_ms(lambda: stock(rows)),
                          candidate_ms=warm_gpu_median_ms(lambda: candidate(rows))))
    return cells


def measure_variants(variants, rows):
    """Rotate the candidate order across matched timing cycles."""
    from statistics import median

    names = list(variants)
    values = {name: [] for name in names}
    for operation in variants.values():
        operation(rows)
    for cycle in range(6):
        offset = cycle % len(names)
        for name in names[offset:] + names[:offset]:
            values[name].append(warm_gpu_median_ms(lambda: variants[name](rows), repetitions=3))
    return {name: median(timings) for name, timings in values.items()}


def measure_stages(selective, rows, oracle, *, stages=None):
    """Timestamp stages in one stream with no synchronization between marks."""
    from statistics import median

    if stages is None:
        stages = ("input_pack", "batched_product", "fp64_sum", "error_bound", "interval", "masked_fallback")
    names = ("start", *stages)
    samples = {name: [] for name in names[1:]}
    selective(rows)
    events = {name: torch.cuda.Event(enable_timing=True) for name in names}

    def mark(name):
        events[name].record()

    for _ in range(7):
        mark("start")
        actual, _ = selective(rows, mark)
        events[names[-1]].synchronize()
        if not torch.equal(bits(actual), bits(oracle)):
            raise ValueError("stage instrumentation changed the output")
        for before, after in zip(names, names[1:]):
            samples[after].append(events[before].elapsed_time(events[after]))
    return {name: median(values) for name, values in samples.items()}


def screen_flash_next(model):
    """Probe an existing checkpoint with synthetic inputs, independent of serving."""
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1:
        raise ValueError("expected one isolated physical GPU")
    architecture = torch.cuda.get_device_properties(0).gcnArchName
    if not architecture.startswith("gfx1201"):
        raise ValueError("unexpected diagnostic GPU")
    if os.getenv("RADIANCE_DIAGNOSTIC_BF16_PRODUCTS") == "1":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    key = "model.language_model.layers.0.linear_attn.out_proj.weight"
    shard, data = projection_weights(model, key=key)
    if data.shape != (2560, 6144):
        raise ValueError("unexpected Flash-Next BF16 checkpoint descriptor")
    reports = []
    for rank in (0, 1):
        packed = np.ascontiguousarray(data[:, rank * 3072:(rank + 1) * 3072])
        weight = torch.from_numpy(packed.view(np.int16)).view(torch.bfloat16).cuda()
        seed = 20251207 + rank
        peers = torch.randn((16, 3072), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).cuda()

        def stock(x):
            return rocm_unquantized_gemm_impl(x, weight, None)

        reports.append(dict(rank=rank, seed=seed, weight_sha256=sha256(packed.tobytes()).hexdigest(),
                            input_sha256=sha256(bits(peers).numpy().tobytes()).hexdigest(),
                            cells=screen_operator(weight, peers, stock, sizes=(1, 4, 8, 16))))
    return dict(architecture=architecture, checkpoint=model.name, shard=shard.name, checkpoint_key=key,
                index_sha256=sha256((model / "model.safetensors.index.json").read_bytes()).hexdigest(),
                operand_scope="checkpoint rank shards, synthetic inputs", reports=reports)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--flash-next":
        report = screen_flash_next(Path(sys.argv[2]))
    else:
        report = screen(*map(Path, sys.argv[1:]))
    print(json.dumps(report, indent=2))
