"""Compare exact Qwen4 score/head receipts only along identical token prefixes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

RANK_SURFACES = {0: {"head", "logits"}, 1: {"head"}}
OUTPUT_ROWS = 8


def private_file(path, limit):
    stat = path.stat()
    if stat.st_mode & 0o077 or not 0 < stat.st_size <= limit:
        raise ValueError(f"capture outside private file bounds: {path.name}")
    return path.read_bytes()


def load_run(root):
    wire = json.loads(private_file(root / "wire.private.json", 16 * 1024))
    arms = {}
    for entry in wire:
        key = (entry["arm"], entry["prompt_tokens"])
        if key in arms or len(entry["tokens"]) != OUTPUT_ROWS:
            raise ValueError("duplicate or incomplete guarded wire")
        arms[key] = entry
    expected = {(kind, count) for kind in ("stock", "cert") for count in (20, 21)}
    if arms.keys() != expected:
        raise ValueError("missing guarded wire")
    owners = {value["request"]: key for key, value in arms.items()}
    tensors = {}
    folder = root / "logits"
    for rank, surfaces in RANK_SURFACES.items():
        records = private_file(folder / f"rank{rank}.jsonl", 128 * 1024).splitlines()
        for line in records:
            row = json.loads(line)
            key = owners[row["request"]]
            offset, surface = row["offset"], row["surface"]
            expected_name = f'{surface}-{rank}-{key[0]}-{row["request"]}-{offset}.raw'
            if (key[0] != row["arm"] or rank != row["rank"] or surface not in surfaces
                    or row["position"] != key[1] - 1 + offset or not 0 <= offset < OUTPUT_ROWS
                    or row["file"] != expected_name):
                raise ValueError("unexpected guarded score row")
            if offset > 0 and row["consumed"] != arms[key]["tokens"][offset - 1]:
                raise ValueError("score row did not consume the reported previous token")
            dtype = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16}[row["dtype"]]
            data = private_file(folder / expected_name, 2 * 1024**2)
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("guarded score data changed")
            value = torch.frombuffer(bytearray(data), dtype=dtype)
            ident = (key, offset, rank, surface)
            if ident in tensors or value.numel() != row["words"]:
                raise ValueError("duplicate or malformed guarded score data")
            tensors[ident] = (row, value)
    count = len(expected) * OUTPUT_ROWS * sum(map(len, RANK_SURFACES.values()))
    if len(tensors) != count:
        raise ValueError("guarded score panel is incomplete")
    return arms, tensors


def compare(left, right, left_key, right_key):
    left_wire, left_values = left
    right_wire, right_values = right
    a, b = left_wire[left_key], right_wire[right_key]
    rows = []
    for offset in range(OUTPUT_ROWS):
        a_row, x = left_values[(left_key, offset, 0, "logits")]
        b_row, y = right_values[(right_key, offset, 0, "logits")]
        if a_row["consumed"] != b_row["consumed"] or x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("compared logits lack a matched token or numeric descriptor")
        x, y = x.float(), y.float()
        if torch.isnan(x).any() or torch.isnan(y).any() or torch.isposinf(x).any() or torch.isposinf(y).any():
            raise ValueError("invalid score row: NaN or positive infinity")
        left_finite, right_finite = torch.isfinite(x), torch.isfinite(y)
        common = left_finite & right_finite
        if int(common.sum()) < 2:
            raise ValueError("score row needs two common finite scores")
        left_top, right_top = torch.topk(x, 2), torch.topk(y, 2)
        left_max, right_max = x == left_top.values[0], y == right_top.values[0]
        left_token, right_token = a["tokens"][offset], b["tokens"][offset]
        if not (0 <= left_token < x.numel() and 0 <= right_token < y.numel()):
            raise ValueError("emitted token is outside the captured vocabulary")
        agree = left_token == right_token
        rows.append({
            "output_index": offset, "emitted_exact": agree,
            "head_exact": [
                left_values[(left_key, offset, rank, "head")][0]["sha256"]
                == right_values[(right_key, offset, rank, "head")][0]["sha256"]
                for rank in RANK_SURFACES
            ],
            "logits_exact": a_row["sha256"] == b_row["sha256"],
            "argmax_exact": int(left_top.indices[0]) == int(right_top.indices[0]),
            "finite_support_different": int((left_finite != right_finite).sum()),
            "argmax_set_exact": bool(torch.equal(left_max, right_max)),
            "left_max_tie_count": int(left_max.sum()),
            "right_max_tie_count": int(right_max.sum()),
            "left_emitted_is_maximal": bool(left_max[left_token]),
            "right_emitted_is_maximal": bool(right_max[right_token]),
            "left_emitted_is_right_maximal": bool(right_max[left_token]),
            "right_emitted_is_left_maximal": bool(left_max[right_token]),
            "left_margin": float(left_top.values[0] - left_top.values[1]),
            "right_margin": float(right_top.values[0] - right_top.values[1]),
            "max_finite_abs_delta": float((x[common] - y[common]).abs().max()),
        })
        if not agree:
            break
    return rows


def verify_full_window(root):
    enabled = private_file(root / "wire.private.json", 16 * 1024)
    disabled = private_file(root / "probe-off/wire.private.json", 16 * 1024)
    if enabled != disabled:
        raise ValueError("The private logit probe changed the returned tokens or text")
    rows = json.loads((root / "full-replay-telemetry.json").read_text())
    actual = {(row["mode"], row["unpadded"], row["padded"], row["padding"]):
              row["iterations"] for row in rows}
    expected = {("NONE", 20, 20, 0): 2, ("NONE", 21, 21, 0): 2,
                ("FULL", 1, 1, 0): 4 * (OUTPUT_ROWS - 1)}
    if len(rows) != len(actual) or actual != expected:
        raise ValueError("Private score capture did not use the expected FULL runtime geometry")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eager", type=Path)
    parser.add_argument("piecewise", type=Path)
    parser.add_argument("--full-decode", action="store_true")
    args = parser.parse_args()
    a, b = load_run(args.eager), load_run(args.piecewise)
    result = {}
    for count in (20, 21):
        stock, cert = ("stock", count), ("cert", count)
        result[count] = {
            "stock_eager_against_graph": compare(a, b, stock, stock),
            "cert_eager_against_graph": compare(a, b, cert, cert),
            "stock_against_cert_eager": compare(a, a, stock, cert),
            "stock_against_cert_graph": compare(b, b, stock, cert),
        }
    if args.full_decode:
        result = dict(runtime=verify_full_window(args.piecewise), observer_wire_exact=True,
                      comparisons=result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
