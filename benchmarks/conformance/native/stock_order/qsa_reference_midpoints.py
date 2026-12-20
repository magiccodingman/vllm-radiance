"""Independently adjudicate BF16 rounding across a sealed QSA focal span."""
import argparse
import json
from pathlib import Path

from qsa_exact_operation_panel import digest, load_panel, load_weight
from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection


def run(model, captures, seal):
    manifest = json.loads(seal.read_text())
    weight = load_weight(model, manifest)
    observations = []
    cached = {}
    for rank in (0, 1):
        for size in (2846, 2853):
            data, _, focal = load_panel(captures, manifest, rank, size)
            rows = data[focal]
            fingerprint = digest(rows)
            if fingerprint not in cached:
                reference, evidence = certify_fp64_bf16_projection(rows, weight)
                cached[fingerprint] = dict(canonical_sha256=digest(reference), **evidence)
            observations.append(dict(rank=rank, geometry=size, input_sha256=fingerprint,
                                     **cached[fingerprint]))
    return dict(layer=manifest["layer"], weight_sha256=manifest["weight"],
                distinct_focal_inputs=len(cached), observations=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "captures", "seal"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
