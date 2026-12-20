"""Independent BF16 rounding checks for the RDNA4 gated norm candidate."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from radiance_gdn_norm_candidate import fused_norm


def round_bf16_normal(value):
    magnitude = value.abs()
    if ((magnitude > 0) & (magnitude < torch.finfo(torch.bfloat16).tiny)).any():
        raise ValueError("Panel unexpectedly includes BF16 subnormal results")
    if not value.isfinite().all() or magnitude.max() >= torch.finfo(torch.bfloat16).max:
        raise ValueError("Panel exceeds finite BF16 range")
    fraction, exponent = torch.frexp(magnitude)
    # Construct the target value directly in FP64, with ties rounded to even.
    # Conversion of that exact BF16 value cannot introduce double rounding.
    rounded = torch.ldexp(torch.round(fraction * 256), exponent - 8)
    return rounded.copysign(value).to(torch.bfloat16)


def oracle(x, z, weight, epsilon):
    a, b, w = x.double(), z.double(), weight.double()
    exact = ((a * (a.square().mean(-1, keepdim=True) + epsilon).rsqrt()) * w) * b.sigmoid()
    return round_bf16_normal(exact)


def strided(tensor, stride):
    value = torch.empty_strided(tensor.shape, stride, dtype=tensor.dtype, device="cuda")
    value.copy_(tensor)
    return value


def differences(actual, expected):
    return int((actual.cpu().view(torch.int16) != expected.cpu().view(torch.int16)).sum())


def make_graph(function):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        function()
        function()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = function()
    return graph, out


@torch.inference_mode()
def main(path, packaged=False):
    if torch.cuda.mem_get_info()[0] < 128 * 1024**2:
        raise SystemExit("Insufficient GPU headroom for graph panel")
    with path.open("rb") as stream:
        fixtures = torch.load(stream, map_location="cpu", weights_only=True)
    metadata, tensors = fixtures[8]
    weight, epsilon = tensors["weight"], metadata["epsilon"]
    device_weight = weight.to("cuda")
    # Exclude the original focal rows. Retain the checkpoint weight and the
    # authentic peer operands, then add independently seeded bounded inputs.
    peer_start = 4 - 4 * metadata["slot"]
    results = []
    for seed, x_scale, z_scale in ((1461, 0.01, 0.25), (1462, 0.15, 1.0),
                                  (1463, 1.0, 3.0), (1464, 2.0, 6.0)):
        generator = torch.Generator().manual_seed(seed)
        shape = (64, 16, 128)
        x = (torch.randn(shape, generator=generator) * x_scale).to(torch.bfloat16)
        z = (torch.randn(shape, generator=generator) * z_scale).clamp(-18, 18).to(torch.bfloat16)
        x[:4].copy_(tensors["x"][peer_start:peer_start + 4])
        z[:4].copy_(tensors["z"][peer_start:peer_start + 4])
        expected = oracle(x, z, weight, epsilon)
        for count in (4, 8, 16, 32, 64):
            xd = strided(x[:count], metadata["input_strides"])
            zd = strided(z[:count], metadata["gate_strides"])
            for variant in ("precise_sigmoid", "fp64"):
                def kernel():
                    if packaged and variant == "fp64":
                        from vllm.radiance_gdn_norm_fp64 import gated_norm_fp64

                        return gated_norm_fp64(
                            xd, zd, device_weight, epsilon=epsilon, activation="sigmoid",
                            norm_before_gate=True, group_size=None,
                        )
                    return fused_norm(xd, zd, device_weight, epsilon, variant)

                eager = kernel()
                graph, out = make_graph(kernel)
                graph.replay()
                eager_graph = differences(out, eager)
                xd.copy_(x[:count].flip(0))
                zd.copy_(z[:count].flip(0))
                graph.replay()
                relocated = differences(out, eager.flip(0))
                xd.copy_(x[:count])
                zd.copy_(z[:count])
                graph.replay()
                restored = differences(out, eager)
                mismatch = (eager.cpu().view(torch.int16) != expected[:count].view(torch.int16)).nonzero()
                results.append(dict(
                    seed=seed, x_scale=x_scale, z_scale=z_scale, tokens=count, variant=variant,
                    words=expected[:count].numel(), reference_mismatches=len(mismatch),
                    first_mismatch_indices=mismatch[:8].tolist(),
                    authentic_peer_mismatches=differences(eager[:4], expected[:4]),
                    eager_graph_mismatches=eager_graph, relocated_mismatches=relocated,
                    restored_mismatches=restored,
                ))
    print(json.dumps(dict(fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          fp64_source="installed" if packaged else "research", cases=results), indent=2))
    parity_fields = ("authentic_peer_mismatches", "eager_graph_mismatches",
                     "relocated_mismatches", "restored_mismatches")
    if any(row[field] for row in results for field in parity_fields):
        raise SystemExit("GDN rounding panel failed graph or authentic-peer parity")
    if any(row["reference_mismatches"] for row in results if row["variant"] == "fp64"):
        raise SystemExit("FP64 fused candidate failed the independent rounding reference")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("fixture", type=Path)
parser.add_argument("--packaged-fp64", action="store_true")
args = parser.parse_args()
main(args.fixture, packaged=args.packaged_fp64)
