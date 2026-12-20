"""Locate the first same-history MTP token difference from private wires."""

import argparse
import json
import math
from pathlib import Path


def margin(scores):
    values = sorted((v for v in scores.values() if math.isfinite(v)), reverse=True)
    return values[0] - values[1] if len(values) >= 2 else None


def validate_case(case):
    initial, repeat = case["initial"], case["repeat"]
    size = len(initial["ids"])
    if size == 0 or any(len(trace[key]) != size for trace in (initial, repeat)
                        for key in ("ids", "top", "chosen")):
        raise ValueError("token IDs and score rows do not align")
    return initial


def analyze(first, second):
    if first.keys() != second.keys():
        raise ValueError("target and MTP fixture sets differ")
    results = {}
    for key in first:
        a, b = first[key], second[key]
        left, right = validate_case(a), validate_case(b)
        pos = next((i for i, (x,y) in enumerate(zip(left["ids"], right["ids"], strict=True)) if x != y), None)
        observed = dict(target_token_repeat=left["ids"]==a["repeat"]["ids"],
                        mtp_token_repeat=right["ids"]==b["repeat"]["ids"],
                        target_full_repeat=left==a["repeat"], mtp_full_repeat=right==b["repeat"],
                        first_difference_index=pos)
        if pos is not None:
            lval, rval = left["top"][pos], right["top"][pos]
            if not lval or not rval:
                raise ValueError("missing top-logprob evidence at first difference")
            shared = {k for k in set(lval) & set(rval) if math.isfinite(lval[k]) and math.isfinite(rval[k])}
            observed.update(target_top2_margin=margin(lval),mtp_top2_margin=margin(rval),
                            common_top_entries=len(shared),
                            max_shared_logprob_diff=max((abs(lval[key]-rval[key]) for key in shared),default=None))
        results[key] = observed
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    args=p.parse_args()
    a,b=(json.loads((args.run/f"{mode}.private.json").read_text()) for mode in ("control","mtp"))
    print(json.dumps(analyze(a,b),indent=2))
