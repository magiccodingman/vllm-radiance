"""Screen MHM HC-up on authenticated paired prefill rows and a frozen gate."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16, warm_gpu_median_ms
from verifier_projection_panel import assess_graph


def bits(value):
    return value.detach().cpu().contiguous().view(torch.int16)


def read_capture(root, manifest, name):
    path = root / name
    if path.stat().st_size > 32 * 1024**2 or sha256(path.read_bytes()).hexdigest() != manifest[name]:
        raise ValueError(f"HC operand capture failed custody: {name}")
    return torch.load(path, map_location="cpu", weights_only=True)


def fidelity(value, reference):
    mismatch = bits(value) != bits(reference)
    delta = (value.cpu().float() - reference.cpu().float()).abs()
    return dict(differences=int(mismatch.sum()), max_absolute_error=float(delta.max()),
                first_differing_positions=mismatch.nonzero()[:16].tolist())


def screen(root, receipt):
    from bf16_dual_wmma_prefill import launch
    from mhm_live_shared import differences
    from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    if torch.cuda.device_count() != 1:
        raise ValueError("expected one isolated physical GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not arch.startswith("gfx1201"):
        raise ValueError("unexpected physical GPU")
    manifest = json.loads(receipt.read_text())
    results = []
    for rank in (0, 1):
        weight = read_capture(root, manifest, f"hc-gemm-weight-rank{rank}.pt")
        captures = [
            read_capture(root, manifest, f"hc-gemm-0-device-a-resume-rank{rank}-m{m}.pt")
            for m in (1737, 1738)
        ]
        if weight.shape != (8192, 256) or weight.dtype != torch.bfloat16:
            raise ValueError("unexpected HC checkpoint descriptor")
        for m, capture in zip((1737, 1738), captures, strict=True):
            if (capture["spans"] != [(m - 1737, m)]
                    or capture["lowrank"].shape != (m, 256)
                    or capture["gate"].shape != (m, 8192)
                    or any(capture[k].dtype != torch.bfloat16 for k in ("lowrank", "gate"))):
                raise ValueError("HC row ownership or geometry changed")
        aligned = [capture["lowrank"][i:] for i, capture in enumerate(captures)]
        equal = (bits(aligned[0]) == bits(aligned[1])).all(dim=1)
        indices = torch.where(equal)[0]
        if len(indices) != 1735:
            raise ValueError("unexpected paired operand population")
        selected = indices[torch.linspace(0, len(indices) - 1, 32).long()]
        rows = aligned[0][selected].cuda()
        gpu_weight = weight.cuda()
        reference = round_fp64_to_bf16(rows.cpu().double() @ weight.double().T)
        cols = torch.arange(0, 8192, 128)
        exact = torch.tensor(
            [exact_dot_bf16(bits(rows[0]).view(torch.uint16).tolist(),
                           bits(weight[col]).view(torch.uint16).tolist()) for col in cols],
            dtype=torch.int32,
        ).to(torch.int16)
        if not torch.equal(bits(reference[0, cols]), exact):
            raise ValueError("HC FP64 and independent integer probes disagree")
        frozen = [capture["gate"][i:][selected] for i, capture in enumerate(captures)]
        if differences(*frozen):
            raise ValueError("stable historical gate control changed")
        variants = {}
        for mode in ("dual", "group2"):
            def project(x):
                x = x.contiguous()
                value = torch.empty((len(x), len(weight)), device=x.device, dtype=x.dtype)
                launch(mode, x, gpu_weight, value, 64)
                return value

            base = project(rows)
            packed = [project(capture["lowrank"].cuda())[selected.to(rows.device) + i]
                      for i, capture in enumerate(captures)]
            variants[mode] = dict(
                reference=fidelity(base, reference),
                historical_gate=fidelity(base, frozen[0]),
                integer_word_differences=int((bits(base[0, cols]) != exact).sum()),
                packed_placement_differences=[differences(x, base) for x in packed],
                permutation_differences=differences(base, project(rows.flip(0)).flip(0)),
                graph=assess_graph(rows[:8], base[:8], project, project),
                m32_ms=warm_gpu_median_ms(lambda: project(rows)),
            )
        results.append(dict(rank=rank, authenticated_pair_rows=len(indices),
                            sampled_rows=selected.tolist(), integer_words=len(exact),
                            historical_gate_reference=fidelity(frozen[0], reference),
                            invariant_replay_differences=differences(
                                linear_batch_invariant(rows, gpu_weight), frozen[0]),
                            variants=variants))
    return dict(architecture=arch, operand_scope="paired live HC-up operands; experimental invariant gate control",
                results=results)


def certify_authenticated_hc_up(root, receipt, previous):
    """Certify all channels of the same sampled authentic HC-up focal rows."""
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

    manifest = json.loads(receipt.read_text())
    records = json.loads(previous.read_text())["results"]
    if {record["rank"] for record in records} != {0, 1}:
        raise ValueError("HC-up reference requires both prior rank receipts")
    results = []
    for record in records:
        rank = record["rank"]
        weight = read_capture(root, manifest, f"hc-gemm-weight-rank{rank}.pt")
        captures = [read_capture(root, manifest, f"hc-gemm-0-device-a-resume-rank{rank}-m{m}.pt")
                    for m in (1737, 1738)]
        indices = record["sampled_rows"]
        if (weight.shape != (8192, 256) or weight.dtype != torch.bfloat16 or len(indices) != 32
                or any(type(i) is not int or not 0 <= i < 1737 for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("HC-up reference requires the retained sampled descriptor")
        for i, capture in enumerate(captures):
            size = 1737 + i
            if (capture["spans"] != [(i, size)] or capture["lowrank"].shape != (size, 256)
                    or capture["gate"].shape != (size, 8192)
                    or any(capture[key].dtype != torch.bfloat16 for key in ("lowrank", "gate"))):
                raise ValueError("HC-up reference capture has an invalid owner span")
        inputs = [capture["lowrank"][i:][indices] for i, capture in enumerate(captures)]
        gates = [capture["gate"][i:][indices] for i, capture in enumerate(captures)]
        if not torch.equal(bits(inputs[0]), bits(inputs[1])) or not torch.equal(bits(gates[0]), bits(gates[1])):
            raise ValueError("HC-up reference changed its paired input or frozen gate")
        exact, certificates = certify_tiled_fp64_bf16_projection(inputs[0], weight, output_tile=2048)
        reverse, _ = certify_tiled_fp64_bf16_projection(inputs[1].flip(0), weight, output_tile=2048)
        if not torch.equal(bits(exact), bits(reverse.flip(0))):
            raise ValueError("HC-up independent arithmetic changed under row reversal")
        results.append(dict(rank=rank, sampled_rows=indices, words=exact.numel(),
                            reference_sha256=sha256(bits(exact).numpy().tobytes()).hexdigest(),
                            invariant_gate_vs_reference=int((bits(gates[0]) != bits(exact)).sum()),
                            prior_mhm_reference_errors={
                                name: v["reference"]["differences"] for name, v in record["variants"].items()},
                            reversed_exact=True, certificates=certificates))
    return results


def certify_stock_hc_up_contradiction(root, manifest, replay, *, replay_current=False):
    """Separate stock placement drift from upstream operand drift before certification."""
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

    if replay_current:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
            raise ValueError("stock HC-up replay requires one isolated gfx1201 device")
    results = []
    for rank in (0, 1):
        weight = read_capture(root, manifest, f"hc-gemm-weight-rank{rank}.pt")
        names = [f"hc-gemm-1-device-a-resume-rank{rank}-m{m}.pt" for m in (1737, 1738)]
        history = {x["source"]: x for x in map(json.loads, (replay / f"rank-{rank}.jsonl").read_text().splitlines())}
        captures = [read_capture(root, manifest, name) for name in names]
        if weight.shape != (8192, 256) or weight.dtype != torch.bfloat16:
            raise ValueError("stock HC-up weight differs from the historical descriptor")
        for offset, (name, capture) in enumerate(zip(names, captures, strict=True)):
            rows = 1737 + offset
            if (capture["spans"] != [(offset, rows)] or capture["lowrank"].shape != (rows, 256)
                    or capture["gate"].shape != (rows, 8192)
                    or any(capture[key].dtype != torch.bfloat16 for key in ("lowrank", "gate"))
                    or not history[name]["replay_same_shape"]["exact"]
                    or history[name]["weight_shape"] != list(weight.shape)):
                raise ValueError("stock HC-up fixture did not reproduce its historical native replay")
        inputs = [capture["lowrank"][i:] for i, capture in enumerate(captures)]
        gates = [capture["gate"][i:] for i, capture in enumerate(captures)]
        same_input = (bits(inputs[0]) == bits(inputs[1])).all(dim=1)
        gate_differences = bits(gates[0]) != bits(gates[1])
        changed_rows = torch.where(same_input & gate_differences.any(dim=1))[0]
        changed_scope = gate_differences.any(dim=1)
        if replay_current:
            gpu_weight = weight.cuda()
            with torch.inference_mode():
                current = [rocm_unquantized_gemm_impl(capture["lowrank"].cuda(), gpu_weight)[i:].cpu()
                           for i, capture in enumerate(captures)]
            current_disagrees = bits(current[0]) != bits(current[1])
            changed_scope |= current_disagrees.any(dim=1)
        selected_changes = torch.where(same_input & changed_scope)[0]
        stable_rows = torch.where(same_input & ~changed_scope)[0]
        if not len(changed_rows) or len(selected_changes) > 64 or not len(stable_rows):
            raise ValueError("stock HC-up contradiction exceeds or misses the bounded screen")
        selected = torch.cat((selected_changes, stable_rows[:8])).sort().values
        exact, certificates = certify_tiled_fp64_bf16_projection(inputs[0][selected], weight, output_tile=2048)
        reverse, _ = certify_tiled_fp64_bf16_projection(inputs[1][selected.flip(0)], weight, output_tile=2048)
        if not torch.equal(bits(exact), bits(reverse.flip(0))):
            raise ValueError("stock HC-up mathematical reference changed under reversal")
        a, b, oracle = bits(gates[0][selected]), bits(gates[1][selected]), bits(exact)
        disagrees = a != b
        report = dict(
            rank=rank, same_input_rows=int(same_input.sum()),
            different_input_rows=int((~same_input).sum()),
            stock_disagreement_rows=changed_rows.tolist(),
            stock_disagreement_words=int(disagrees.sum()),
            first_stock_only_exact=int((disagrees & (a == oracle)).sum()),
            second_stock_only_exact=int((disagrees & (b == oracle)).sum()),
            neither_stock_exact=int((disagrees & (a != oracle) & (b != oracle)).sum()),
            sampled_rows=selected.tolist(), reference_sha256=sha256(oracle.numpy().tobytes()).hexdigest(),
            reversed_exact=True, certificates=certificates,
        )
        if replay_current:
            ca, cb = [bits(value[selected]) for value in current]
            conflict = ca != cb
            report["current_stock"] = dict(
                packed_differences_to_frozen=[int((bits(new) != bits(old)).sum())
                                              for new, old in zip(current, gates, strict=True)],
                disagreement_rows=torch.where(same_input & current_disagrees.any(dim=1))[0].tolist(),
                disagreement_words=int(conflict.sum()),
                first_stock_only_exact=int((conflict & (ca == oracle)).sum()),
                second_stock_only_exact=int((conflict & (cb == oracle)).sum()),
                neither_stock_exact=int((conflict & (ca != oracle) & (cb != oracle)).sum()),
                historical_disputed_coordinates_reproduced=bool(torch.equal(conflict, disagrees)),
            )
        results.append(report)
    return results


if __name__ == "__main__":
    print(json.dumps(screen(*map(Path, sys.argv[1:])), indent=2))
