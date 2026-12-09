"""Exercise the experimental projection API including graph replay."""

import argparse
import json
from contextlib import contextmanager
import os

import torch

from bf16_experimental_backend import PreparedProjection
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, CertifiedArithmetic, Descriptor, Schedule
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


@contextmanager
def rejects(message):
    try:
        yield
    except ValueError as error:
        if message not in str(error):
            raise
    else:
        raise AssertionError(f"expected rejection: {message}")


def alignment_controls():
    n, k = 256, 8192
    descriptor = Descriptor(Arithmetic.GROUP2, n, k)
    schedule = Schedule.HC_K128_ALIGNED
    weight = torch.empty(n * k + 1, device="cuda", dtype=torch.bfloat16)
    with rejects("256-byte-aligned weights"):
        PreparedProjection(descriptor, weight[1:].view(n, k), 1, schedule=schedule)
    plan = PreparedProjection(descriptor, weight[:-1].view(n, k), 1, schedule=schedule)
    inputs = torch.empty(k + 1, device="cuda", dtype=torch.bfloat16)
    with rejects("256-byte-aligned inputs"):
        plan.run(inputs[1:].view(1, k))


def smoke():
    rng = torch.Generator().manual_seed(381002)
    n, k = 128, 2048
    cpu_w = torch.randn((n, k), generator=rng).bfloat16()
    cpu_x = torch.randn((2, k), generator=rng).bfloat16()
    columns = words(cpu_w)
    oracle = [[exact_dot_bf16(row, column) for column in columns] for row in words(cpu_x)]
    weights = cpu_w.cuda()
    focal = cpu_x.cuda()
    out = {}
    for arithmetic in Arithmetic:
        descriptor = Descriptor(arithmetic, n, k)
        solo = PreparedProjection(descriptor, weights, 1)
        fixed = [words(solo.run(row[None])[0]) for row in focal]
        reports = []
        for m in (1, 2, 4, 8, 32, 128, 256, 512, 1418):
            plan = PreparedProjection(descriptor, weights, m)
            inputs = torch.randn((m, k), generator=rng).bfloat16().cuda()
            position = m - 1
            inputs[position].copy_(focal[0])
            plan.run(inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan.run(inputs)
            observed = []
            for index in (0, 1, 0):
                inputs[position].copy_(focal[index])
                graph.replay()
                got = words(plan.output[position])
                if got != fixed[index]:
                    raise AssertionError(f"{arithmetic} changed with M={m} or graph replay")
                if descriptor.rejection_word is not None and got != oracle[index]:
                    raise AssertionError(f"{arithmetic} disagreed with the exact oracle at M={m}")
                observed.append(sum(a != b for a, b in zip(got, oracle[index], strict=True)))
            reports.append({"rows": m, "oracle_mismatch_counts": observed,
                            "explicit_workspace_bytes": plan.workspace_bytes})
        if descriptor.rejection_word is not None:
            invalid = focal[0][None].clone()
            invalid[0, 0] = float("nan")
            if set(words(solo.run(invalid)[0])) != {descriptor.rejection_word}:
                raise AssertionError(f"{arithmetic} did not mark rejected dot products")
        try:
            solo.run(focal[0][None].float())
        except ValueError:
            pass
        else:
            raise AssertionError("incorrect input dtype was admitted")
        out[arithmetic.value] = reports
    return out


def certified_smoke():
    rng = torch.Generator().manual_seed(9201)
    n, k = 128, 2048
    cpu_w = torch.randn((n, k), generator=rng).bfloat16()
    focal = torch.randn((2, k), generator=rng).bfloat16().cuda()
    oracle = [[exact_dot_bf16(row, column) for column in words(cpu_w)] for row in words(focal)]
    weights = cpu_w.cuda()
    results = []
    for arithmetic in CertifiedArithmetic:
        for m in (1, 8, 1424):
            descriptor = Descriptor(arithmetic, n, k, fallback_capacity=m*n // 8)
            plan = PreparedProjection(descriptor, weights, m)
            inputs = torch.randn((m, k), generator=rng).bfloat16().cuda()
            target = m - 1
            inputs[target].copy_(focal[0])
            plan.run(inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan.run(inputs)
            for index in (0, 1, 0):
                inputs[target].copy_(focal[index])
                graph.replay()
                if words(plan.output[target:target+1])[0] != oracle[index]:
                    raise RuntimeError("certified prepared graph disagrees with the focal oracle")
            other = inputs.clone()
            other[target].copy_(focal[1])
            if words(plan.run(other)[target:target+1])[0] != oracle[1]:
                raise RuntimeError("prepared plan kept an old input pointer")
            graph.replay()
            if words(plan.output[target:target+1])[0] != oracle[0]:
                raise RuntimeError("eager input replacement changed the captured graph pointer")
            results.append(dict(arithmetic=arithmetic.value, m=m, n=n, checked_words=5*n,
                                workspace_bytes=plan.workspace_bytes))
        x = torch.zeros((1, k), device=weights.device, dtype=weights.dtype)
        x[0, :3] = torch.tensor([2.0**80, 1, -(2.0**80)], device=x.device, dtype=x.dtype)
        one = torch.ones_like(weights)
        arms = ((n, False, 0x7FC0), (n, True, 0x3F80), (1, True, 0x7FC0))
        for capacity, extended, expected in arms:
            plan = PreparedProjection(Descriptor(arithmetic, n, k, capacity, extended), one, 1)
            if words(plan.run(x))[0] != [expected] * n:
                raise RuntimeError("prepared route changed the requested fallback contract")
        results.append(dict(arithmetic=arithmetic.value, fallback_controls=[case[-1] for case in arms]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certified", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if args.certified:
        print(json.dumps(certified_smoke(), indent=2))
    else:
        alignment_controls()
        print(json.dumps(smoke(), indent=2))
