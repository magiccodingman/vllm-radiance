"""Measure graph-safe K-only exact projection on sealed packed QSA operands."""
import argparse
import json
from pathlib import Path

import torch

from bf16_partials_device import fused_partition_center
from qsa_exact_operation_panel import bits, build_partitioned_exact_projection, digest, load_panel, load_weight
from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, warm_gpu_median_ms
from verifier_projection_panel import assess_projection_replay_witness, capture_projection_graph


def assess_owned_key_replay(value, stock, exact_key, project_stock, project_key, focal):
    """Refresh the fixed-size device mask and operands without recapturing."""
    start, stop = focal.start, focal.stop
    owner = torch.zeros((len(value), 1), dtype=torch.bool, device=value.device)
    owner[start:stop] = True
    static_mask = owner.clone()
    no_owner = torch.zeros_like(owner)
    reversed_value = value.flip(0).contiguous()
    reversed_stock = project_stock(reversed_value)
    reversed_key = exact_key.flip(0).contiguous()

    def apply(rows):
        packed = project_stock(rows)
        key = torch.where(static_mask, project_key(rows), packed[:, 512:])
        return torch.cat((packed[:, :512], key), dim=1)

    graph, static, output = capture_projection_graph(value.clone(), apply, None)
    cases = (
        ("owned", value, stock, exact_key, owner),
        ("all_stock", value, stock, exact_key, no_owner),
        ("peer_to_owner", value, stock, exact_key, ~owner),
        ("reversed", reversed_value, reversed_stock, reversed_key, owner.flip(0).contiguous()),
        ("restored", value, stock, exact_key, owner),
    )
    report = {}
    for name, rows, expected_stock, expected_key, mask in cases:
        static.copy_(rows)
        static_mask.copy_(mask)
        output.fill_(float("nan"))
        graph.replay()
        active = mask[:, 0]
        measured = dict(
            owned_rows=int(active.sum()),
            stock_q_exact=torch.equal(bits(output[:, :512]), bits(expected_stock[:, :512])),
            peer_k_exact=torch.equal(bits(output[~active, 512:]), bits(expected_stock[~active, 512:])),
            owned_k_exact=torch.equal(bits(output[active, 512:]), bits(expected_key[active])),
            stock_differing_owned_words=int((bits(expected_stock[active, 512:]) !=
                                             bits(expected_key[active])).sum()),
        )
        if not all(measured[key] for key in ("stock_q_exact", "peer_k_exact", "owned_k_exact")):
            raise ValueError(f"captured K owner selection failed at {name}: {measured}")
        if measured["owned_rows"] and not measured["stock_differing_owned_words"]:
            raise ValueError(f"missing numerical negative control at {name}")
        report[name] = measured
    return report


def screen(model, captures, manifest_path, *, ownership_mask=False):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    manifest = json.loads(manifest_path.read_text())
    if manifest["layer"] not in (11, 19) or manifest["span"] != 1424:
        raise ValueError("expected a sealed layer-11 or layer-19 packed panel")
    cpu_weight = load_weight(model, manifest)
    weight = cpu_weight.cuda()
    k_weight = weight[512:].contiguous()
    canonical_k, _, k_tiles = build_partitioned_exact_projection(
        k_weight, fused_center=fused_partition_center)
    canonical_qk, _, qk_tiles = build_partitioned_exact_projection(
        weight, fused_center=fused_partition_center)
    results = []
    for rank in (0, 1):
        for size in (2846, 2853):
            inputs, stock, focal = load_panel(captures, manifest, rank, size)
            references = []
            for tile in inputs.split(512):
                reference, proof = certify_fp64_bf16_projection(tile, cpu_weight[512:])
                if proof["failed_coordinates"]:
                    raise ValueError("independent exact K certification failed")
                references.append(reference)
            value = inputs.cuda()
            expected = torch.cat(references).cuda()
            if manifest["layer"] == 11:
                anchor = manifest["ranks"][str(rank)][str(size)]["focal_k_reference"]
                if digest(expected[focal]) != anchor:
                    raise ValueError("isolated K reference differs from authentic serving K")
            packed_stock = rocm_unquantized_gemm_impl(value, weight, None)
            if not torch.equal(bits(packed_stock[focal]), bits(stock)):
                raise ValueError("stock packed projection does not reproduce the frozen focal rows")
            projected = canonical_k(value)
            if not torch.equal(bits(projected), bits(expected)) or not torch.equal(
                bits(canonical_qk(value)[:, 512:]), bits(expected)
            ):
                raise ValueError("K-specific and packed candidates must match the independent reference")
            graph = assess_projection_replay_witness(
                value, expected, canonical_k,
                changed=value.flip(0).contiguous(), changed_oracle=expected.flip(0).contiguous())
            ownership = assess_owned_key_replay(
                value, packed_stock, expected,
                lambda rows: rocm_unquantized_gemm_impl(rows, weight, None),
                canonical_k, focal,
            ) if ownership_mask else None
            results.append(dict(rank=rank, packed_rows=size, reference_sha256=digest(expected),
                                graph=graph,
                                ownership=ownership,
                                stock_qk_ms=warm_gpu_median_ms(lambda: rocm_unquantized_gemm_impl(value, weight, None)),
                                exact_qk_ms=warm_gpu_median_ms(lambda: canonical_qk(value)),
                                exact_k_ms=warm_gpu_median_ms(lambda: canonical_k(value))))
    return dict(layer=manifest["layer"], k_tiles=k_tiles, qk_tiles=qk_tiles, rows=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "captures", "manifest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ownership-mask", action="store_true")
    args = parser.parse_args()
    print(json.dumps(screen(args.model, args.captures, args.manifest, ownership_mask=args.ownership_mask), indent=2))
