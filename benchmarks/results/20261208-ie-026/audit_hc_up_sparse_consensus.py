"""Bounded CPU audit of equal-stock words outside a sealed sparse HC-up repair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from replay_qwen4_attention_hc_up import frames, SITES


def checkpoint_bf16_words(model, key, shape):
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    with (model / index[key]).open("rb") as handle:
        size, = struct.unpack("<Q", handle.read(8))
        if size > 16 * 1024**2:
            raise ValueError("unexpected safetensors header size")
        header = json.loads(handle.read(size))
        tensor = header[key]
        first, stop = tensor["data_offsets"]
        if (first < 0 or stop - first > 16 * 1024**2
                or (tensor["dtype"], tensor["shape"], stop-first) != ("BF16", list(shape), 2*shape[0]*shape[1])):
            raise ValueError("unexpected BF16 checkpoint weight geometry")
        handle.seek(8 + size + first)
        raw = handle.read(stop-first)
    return np.frombuffer(raw, "<u2").reshape(shape)


def operand_weight(model, site, expected_hash):
    _, _, module, _, layer = SITES[site]
    key = f"model.language_model.layers.{layer}.{module}.input_mix_weight_up.weight"
    weight = checkpoint_bf16_words(model, key, (8192, 256))
    if sha256(weight.tobytes()).hexdigest() != expected_hash:
        raise ValueError("captured checkpoint weight digest differs")
    return key, weight


def short_list(lhs, weight):
    def expand(words):
        return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    # This two-step rounding is a shortlist only. Every reported witness goes
    # through the independent integer dot; absence of a witness proves nothing.
    acc = np.asarray(expand(lhs) @ expand(weight).T, dtype=np.float32).view(np.uint32)
    return ((acc + 32767 + ((acc >> 16) & 1)) >> 16).astype(np.uint16)


def screen(lhs, weight, stock, consensus, excluded):
    estimate = short_list(lhs, weight)
    suspects = np.argwhere(consensus & (estimate != stock))
    checked = 0
    witnesses = []
    for row, col in suspects.tolist():
        if (row, col) in excluded:
            continue
        checked += 1
        exact = exact_dot_bf16(lhs[row].tolist(), weight[col].tolist())
        if exact != int(stock[row, col]):
            witnesses.append({"row": row, "column": col, "equal_stock_word": int(stock[row,col]),
                              "integer_dot_word": exact,
                              "input_row_sha256": sha256(lhs[row].tobytes()).hexdigest(),
                              "weight_row_sha256": sha256(weight[col].tobytes()).hexdigest()})
            if len(witnesses) == 16:
                break
    return {"eligible_stock_consensus_words": int(consensus.sum()),
            "shortlisted": len(suspects), "integer_dots_checked": checked, "witnesses": witnesses}


def audit(capture, model, plan_file, rank, site):
    plan = json.loads(plan_file.read_bytes())
    if plan["rank"] != rank or plan.get("site", site) != site:
        raise ValueError("plan ownership mismatch")
    arms = {p["rows"]: p for p in plan["full_intervention_plan"]}
    if set(arms) != {2164, 2292}:
        raise ValueError("incomplete matched plan")
    key, weight = operand_weight(model, site, plan["weight_sha256"])
    groups = frames(capture / "observations", rank, site)
    lhs = None
    stock = None
    outputs = []
    observed = set()
    for rows, start, packed, focal_out in groups:
        if rows not in arms:
            continue
        arm = arms[rows]
        if (start != arm["start"] or arm["span"] != 2164
                or sha256(packed).hexdigest() != arm["input_sha256"]):
            raise ValueError("packed input differs from sealed original")
        span = np.frombuffer(packed, "<u2").reshape(rows, 256)[start:start+128]
        word = np.frombuffer(focal_out, "<u2").reshape(128, 8192)
        if lhs is None:
            lhs, stock = span, word
        elif not np.array_equal(lhs, span):
            raise ValueError("stock outputs have different focal operands")
        observed.add(rows)
        outputs.append(word)
    if observed != set(arms):
        raise ValueError("missing matched stock geometry")
    consensus = np.logical_and.reduce([out == stock for out in outputs])
    excluded = {(r,c) for arm in arms.values() for r,c,_,_ in arm["updates"]}
    for r,c in excluded:
        if r < 128 and consensus[r,c]:
            raise ValueError("unchanged stock word unexpectedly in sparse repair")
    return dict(site=site, rank=rank, capture=capture.name, checkpoint_key=key,
                weight_sha256=plan["weight_sha256"], plan_sha256=sha256(plan_file.read_bytes()).hexdigest(),
                rows_scanned=128, columns_scanned=8192, matched_stock_samples=len(outputs),
                **screen(lhs, weight, stock, consensus, excluded))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "model", "plan"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--rank", type=int, choices=(0, 1), required=True)
    ap.add_argument("--site", choices=SITES, required=True)
    args = ap.parse_args()
    print(json.dumps(audit(args.capture, args.model, args.plan, args.rank, args.site), indent=2))
