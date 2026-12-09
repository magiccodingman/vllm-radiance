"""Capture only the two missing layer-4 normalized rows and stock outputs."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path("/width-layer-captures")


def capture(label, rank, actual, linear, low, stock, weight):
    from replay_gemm import raw, digest

    site, row = ("layer4_attention", 0) if label == "solo-trace" else ("held_out_key", 1)
    expected_rows = 1 if site == "layer4_attention" else 1418
    if (tuple(actual.shape) != (expected_rows, 8192)
            or tuple(actual.stride()) != (8192, 1) or low != 256):
        raise ValueError("unexpected missing-witness layout")
    x = actual[row:row+1]
    output = stock if row == 0 else linear(x)[0, :low]
    expected = json.loads((ROOT / "frozen/prerequisite.json").read_text())[site]["receipts"][str(rank)]
    stem = ROOT / f"custody-{site}-rank{rank}"
    input_bytes, output_bytes = raw(x[0]), raw(output)
    for kind, data, length in (("input", input_bytes, 16384), ("stock", output_bytes, 512)):
        if len(data) != length:
            raise ValueError("unexpected BF16 row byte length")
        with (ROOT / f"{stem.name}-{kind}.bin").open("xb") as stream:
            stream.write(data)
    receipt = dict(site=site, rank=rank, row=row, m=expected_rows, strides=list(actual.stride()),
                   activation_sha256=sha256(input_bytes).hexdigest(),
                   exact_stock_sha256=sha256(output_bytes).hexdigest(),
                   loaded_weight_sha256=digest(weight), historical=expected)
    receipt["exact"] = all(receipt[k] == v for k, v in expected.items())
    with stem.with_suffix(".json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    if not receipt["exact"]:
        raise ValueError("captured missing witness differs from frozen hashes")
