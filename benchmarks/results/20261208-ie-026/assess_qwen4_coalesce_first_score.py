"""Compare first pre-sampler scores for the frozen synthetic answer crossover."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from assess_qwen4_prefill_logit_probe import private_file


ARMS = {"704": "stock", "705": "cert", "706": "cert", "707": "stock"}


def load_panel(root, frozen):
    result = json.loads((root / "tp1-answers-assessed.json").read_text())
    reference = json.loads(frozen.read_text())
    fields = ("task", "arm", "tag", "prompt_tokens", "exact_answer", "wire_sha256")
    if [[row[key] for key in fields] for row in result["requests"]] != [
            [row[key] for key in fields] for row in reference["requests"]]:
        raise ValueError("The captured run changed the frozen answer panel")
    tp_size = len(result["guarded_events"])
    if tp_size not in (1, 2) or result["image"] != reference["image"]:
        raise ValueError("Unexpected answer capture image or TP profile")
    scores = {}
    heads = {}
    input_ids = set()
    for rank in range(tp_size):
        path = root / "logits" / f"rank{rank}.jsonl"
        surfaces = {"head", "logits"} if rank == 0 else {"head"}
        expected = {(tag, surface) for tag in ARMS for surface in surfaces}
        seen = set()
        for line in private_file(path, 64 * 1024).splitlines():
            row = json.loads(line)
            tag, surface = row["request"], row["surface"]
            key = tag, surface
            if (key not in expected or key in seen or row["rank"] != rank or row["arm"] != ARMS[tag]
                    or row["position"] != 36 or row["offset"] != 0):
                raise ValueError("First-score capture does not match the frozen request and position")
            name = f"{surface}-{rank}-{ARMS[tag]}-{tag}-0.raw"
            if row["file"] != name:
                raise ValueError("Invalid raw-score capture filename")
            payload = private_file(root / "logits" / name, 2 * 1024**2)
            digest = sha256(payload).hexdigest()
            if digest != row["sha256"]:
                raise ValueError("Raw-score payload fingerprint changed")
            dtype = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16}[row["dtype"]]
            value = torch.frombuffer(bytearray(payload), dtype=dtype)
            if value.numel() != row["words"]:
                raise ValueError("Raw-score payload geometry changed")
            if surface == "head":
                heads[tag, rank] = digest
            else:
                scores[tag] = value.float()
            input_ids.add(row["consumed"])
            seen.add(key)
        if seen != expected:
            raise ValueError("Missing first-score identities")
    if len(input_ids) != 1:
        raise ValueError("Captured requests did not consume the same last prompt token")
    return result["image"], tp_size, heads, scores


def comparison(left, right):
    if left.shape != right.shape or any(
            torch.isnan(row).any() or torch.isposinf(row).any() for row in (left, right)):
        raise ValueError("First-score vectors have an invalid descriptor")
    valid = torch.isfinite(left) & torch.isfinite(right)
    if int(valid.sum()) < 2:
        raise ValueError("First-score comparison requires two shared finite logits")
    return dict(exact=bool(torch.equal(left, right)),
                common_finite=int(valid.sum()),
                max_abs_delta=float((left[valid] - right[valid]).abs().max()))


def summary(root, frozen):
    image, tp_size, heads, scores = load_panel(root, frozen)
    for a, b in (("704", "707"), ("705", "706")):
        if (not comparison(scores[a], scores[b])["exact"]
                or any(heads[a, rank] != heads[b, rank] for rank in range(tp_size))):
            raise ValueError("Within-arm first-score capture was not repeatable")
    arms = {}
    for tag in ("704", "705"):
        emit = scores[tag]
        top = torch.topk(emit, 2)
        arms[ARMS[tag]] = dict(top_ids=top.indices.tolist(), top_values=top.values.tolist(),
                               top_margin=float(top.values[0] - top.values[1]),
                               top_ties=int((emit == top.values[0]).sum()),
                               head_sha256=[heads[tag, rank] for rank in range(tp_size)])
    return dict(run=root.name, image=image, tp_size=tp_size, frozen_wire_exact=True,
                repeated_scores_exact=True, position=36, arms=arms,
                stock_against_certified=comparison(scores["704"], scores["705"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.root, args.frozen), indent=2, allow_nan=False))
