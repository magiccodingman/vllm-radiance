"""Verify private raw-logit custody and unchanged capture-only outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from qwen_r9700_lab.invariance_screen import TargetObservation, assess_target_fidelity
from qwen_r9700_lab.linear_policy_evidence import compare_logit_rows


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def requests(root):
    result = {}
    for row in records(root / "results.jsonl"):
        key = row["repeat"], row["arm"]
        if key in result:
            raise ValueError("duplicate request pair")
        result[key] = row
    return result


def check(stock, observed):
    prior, current = requests(stock), requests(observed)
    if len(prior) != 4 or set(prior) != set(current):
        raise ValueError("capture changed request panel")
    for key in prior:
        for a, b in zip(prior[key]["outputs"], current[key]["outputs"], strict=True):
            if a != b:
                raise ValueError(f"capture-only observer changed request outcome in {key}")
    rows, _ = load_vectors(observed, current)
    return dict(exact_capture_control=True, rows=list(rows.values()), owner_counts={0:4,1:4})


def load_vectors(run, panel):
    root = run / "captures"
    scope = json.loads((root / "hc-full-logit-scope.json").read_text())
    positions = {}
    vectors = {}
    for row in records(root / "hc-full-logits.jsonl"):
        owner, offset = row["owner"], row["offset"]
        if owner not in scope or not 0 <= offset < 4 or row["position"] != scope[owner] + offset:
            raise ValueError("raw vector lacks sealed ownership")
        client = int(owner.rsplit("-", 2)[1])
        key = client, offset
        if key in positions:
            raise ValueError("raw vector lacks unique ownership")
        source = root / f"{owner}-{offset}.raw"
        span = source.stat().st_size
        if span != row["raw_bytes"] or not 0 < span <= 2 * 1024**2:
            raise ValueError("raw vector span changed")
        payload = source.read_bytes()
        if sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError("raw vector digest mismatch")
        dtype = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16}[row["dtype"]]
        logits = torch.frombuffer(bytearray(payload), dtype=dtype)
        ids = panel[1, "device-a"]["outputs"][client]["ids"]
        if offset and row["consumed"] != ids[offset - 1]:
            raise ValueError("observed decode token history changed")
        if int(logits.argmax()) != ids[offset]:
            raise ValueError("captured greedy token disagrees with output")
        positions[key] = dict(client=client, offset=offset, position=row["position"], consumed=row["consumed"],
                              vocab_size=logits.numel(), dtype=row["dtype"], raw_bytes=span, sha256=row["sha256"])
        vectors[key] = logits.float().numpy()
    if set(positions) != {(client, offset) for client in (0, 1) for offset in range(4)}:
        raise ValueError("expected four full-vocabulary rows for each owner")
    return dict(sorted(positions.items())), vectors


def compare(stock, candidate, prior_candidate):
    reference, observed, prior = [requests(path) for path in (stock, candidate, prior_candidate)]
    if set(reference) != set(observed) or set(observed) != set(prior) or len(observed) != 4:
        raise ValueError("full-logit replay changed request panel")
    for key in observed:
        if observed[key]["outputs"] != prior[key]["outputs"] or observed[key]["primer_ids"] != prior[key]["primer_ids"]:
            raise ValueError("observer changed frozen intervention outcomes")
        if key != (1, "device-a") and observed[key]["outputs"] != reference[key]["outputs"]:
            raise ValueError("nonintervention request control changed")
    a, av = load_vectors(stock, reference)
    b, bv = load_vectors(candidate, observed)
    probe = sha256((stock / "probe.py").read_bytes()).hexdigest()
    if probe != sha256((candidate / "probe.py").read_bytes()).hexdigest():
        raise ValueError("raw-logit comparison used different request generators")
    compared, excluded, stock_target, candidate_target = [], [], [], []
    for key in a:
        client, step = key
        if any(a[key][field] != b[key][field] for field in ("position", "vocab_size", "dtype")):
            raise ValueError("full-logit row descriptor changed")
        stock_ids = reference[1,"device-a"]["outputs"][client]["ids"]
        candidate_ids = observed[1,"device-a"]["outputs"][client]["ids"]
        for target_rows, row, ids in ((stock_target, a[key], stock_ids), (candidate_target, b[key], candidate_ids)):
            # The exact probe generates a fixed prompt for each client. Bind
            # its runtime position and consumed token to the emitted prefix.
            history = json.dumps([probe, client, row["position"], row["consumed"], ids[:step]],
                                 separators=(",", ":")).encode()
            target_rows.append(TargetObservation(f"client{client}:step{step}", "logits",
                                                 sha256(history).hexdigest(), row["sha256"]))
        if stock_ids[:step] != candidate_ids[:step]:
            excluded.append(dict(client=client,offset=step,reason="generated history diverged"))
            continue
        if a[key]["consumed"] != b[key]["consumed"]:
            raise ValueError("same-history rows consumed different token IDs")
        compared.append(dict(client=client, offset=step, stock_sha256=a[key]["sha256"],
                             candidate_sha256=b[key]["sha256"],
                             metrics=compare_logit_rows(av[key],bv[key],stock_ids[step])))
    fidelity = assess_target_fidelity([(r.case, r.surface) for r in stock_target], stock_target, candidate_target)
    return dict(capture_preserved_prior_intervention=True, matched_history=compared, excluded=excluded,
                full_logit_target_fidelity=fidelity)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock",type=Path)
    parser.add_argument("observed",type=Path)
    parser.add_argument("--prior-candidate",type=Path)
    args=parser.parse_args()
    result = compare(args.stock,args.observed,args.prior_candidate) if args.prior_candidate else check(args.stock,args.observed)
    print(json.dumps(result,indent=2))
