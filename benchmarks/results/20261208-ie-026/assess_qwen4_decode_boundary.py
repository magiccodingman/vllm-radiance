"""Check observer fidelity and localize the first differing decoder boundary."""
import argparse
import json
from pathlib import Path

from assess_qwen4_prefill_logit_probe import load_run, private_file

from ie026_qwen4_decode_boundary import stages

EXPECTED = [
    (layer, stage)
    for layer in range(4)
    for stage in ("entry", "attention-input", "attention-output", "mlp-output")
]


def validate_fidelity(original, observed):
    if (original / "target/image-id.txt").read_bytes() != (observed / "target/image-id.txt").read_bytes():
        raise ValueError("observer changed model image")
    if (original / "gate/heldout.py").read_bytes() != (observed / "gate/heldout.py").read_bytes():
        raise ValueError("observer changed request fixture")
    reference_wire, reference_values = load_run(original)
    observed_wire, observed_values = load_run(observed)
    if reference_wire != observed_wire:
        raise ValueError("observer changed frozen token or text output")
    for key, (metadata, _) in reference_values.items():
        if observed_values[key][0] != metadata:
            raise ValueError(f"observer changed frozen head or score at {key}")
    return observed_wire


def load_boundaries(root, wire, *, focal_row=False, mlp_interval=False, hc_internal=False):
    expected = [(layer, stage) for layer in range(4) for stage in stages(layer, hc_internal)] if mlp_interval else EXPECTED
    result = {}
    for rank in range(2):
        data = json.loads(private_file(root / "boundary" / f"decode-rank{rank}.json", 16 * 1024))
        if (data["rank"] != rank or data["position"] != 20
                or data["consumed"] != wire[("stock", 20)]["tokens"][0]
                or not 1 <= data["padded"] <= (32 if focal_row else 2)
                or [(row["layer"], row["stage"]) for row in data["records"]] != expected):
            raise ValueError("unexpected decode snapshot custody")
        for row in data["records"]:
            shape = row["shape"]
            if (len(shape) != 2 or shape[1] <= 0
                    or (shape[0] != data["padded"] if focal_row else shape[0] not in (1, 2))
                    or (len(row["row_sha256"]) != (64 if focal_row else shape[0]))):
                raise ValueError("unexpected decode snapshot shape")
        result[rank] = data
    if len({(row["mode"], row["consumed"], row["padded"]) for row in result.values()}) != 1:
        raise ValueError("ranks disagree on decode execution")
    return result


def compare(eager, graph):
    ranks = {}
    for rank in range(2):
        a, b = eager[rank], graph[rank]
        if (a["mode"], b["mode"]) != ("NONE", "PIECEWISE"):
            raise ValueError("expected observed eager and PIECEWISE runner modes")
        if a["consumed"] != b["consumed"]:
            raise ValueError("observed decode rows consumed different tokens")
        rows = []
        for left, right in zip(a["records"], b["records"], strict=True):
            comparable = left["shape"][1:] == right["shape"][1:] and left["dtype"] == right["dtype"]
            left_digest = left["row_sha256"]
            right_digest = right["row_sha256"]
            if isinstance(left_digest, list):
                left_digest = left_digest[0]
            if isinstance(right_digest, list):
                right_digest = right_digest[0]
            exact = left_digest == right_digest if comparable else None
            rows.append(dict(layer=left["layer"], stage=left["stage"],
                             eager_shape=left["shape"], graph_shape=right["shape"], exact=exact))
        ranks[rank] = dict(
            eager_mode=a["mode"], graph_mode=b["mode"],
            eager_padded=a["padded"], graph_padded=b["padded"], rows=rows,
        )
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original_eager", "observed_eager", "original_graph", "observed_graph"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mlp-interval", action="store_true")
    parser.add_argument("--hc-internal", action="store_true")
    args = parser.parse_args()
    if args.hc_internal:
        args.mlp_interval = True
    eager_wire = validate_fidelity(args.original_eager, args.observed_eager)
    graph_wire = validate_fidelity(args.original_graph, args.observed_graph)
    if eager_wire[("stock", 20)]["tokens"][0] != graph_wire[("stock", 20)]["tokens"][0]:
        raise ValueError("decode rows have different consumed histories")
    eager = load_boundaries(args.observed_eager, eager_wire, focal_row=args.mlp_interval, mlp_interval=args.mlp_interval, hc_internal=args.hc_internal)
    graph = load_boundaries(args.observed_graph, graph_wire, focal_row=True, mlp_interval=args.mlp_interval, hc_internal=args.hc_internal)
    print(json.dumps(compare(eager, graph), indent=2))


if __name__ == "__main__":
    main()
