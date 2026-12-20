"""Pair one isolated GDN gate with native --enable-logging-iteration-details logs."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from check_gdn_prefix_resume_live import PROMPTS

STEP = re.compile(
    r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
    r"(\d+) generation requests, (\d+) generation tokens"
)


def scheduled_steps(lines, block, budget, cases):
    """Require the ordered cold, primer and resume totals for every serial case."""
    ctx = []
    previous = None
    for line in lines:
        if "Iteration(" not in line:
            continue
        match = STEP.search(line)
        if not match or "(dummy)" in line:
            raise ValueError("unexpected iteration record")
        index, requests, tokens, decode, generated = map(int, match.groups())
        if previous is not None and index != previous + 1:
            raise ValueError("missing or repeated iteration")
        previous = index
        if requests + decode != 1 or bool(tokens) != bool(requests) or bool(generated) != bool(decode):
            raise ValueError("expected serial execution")
        if tokens > budget:
            raise ValueError("prefill exceeds budget")
        if requests:
            ctx.append((index, tokens))
    cursor = 0
    records = []
    for _ in range(cases):
        record = {}
        for name, total in (("cold", 4 * block + 11), ("primer", 2 * block + 1),
                            ("resumed", 2 * block + 11)):
            steps = []
            while total > 0:
                if cursor == len(ctx):
                    raise ValueError("missing context iteration")
                index, tokens = ctx[cursor]
                cursor += 1
                steps.append({"index": index, "tokens": tokens})
                total -= tokens
            if total != 0 or (name == "resumed" and len(steps) != 1):
                raise ValueError(f"unexpected {name} geometry: {steps}")
            record[name] = steps
        records.append(record)
    if cursor != len(ctx):
        raise ValueError("unexpected additional context")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    raw = args.receipt.read_bytes()
    receipt = json.loads(raw)
    log = args.log.read_bytes()
    cases = receipt["cases"]
    if (receipt["passed"] is not True or len(cases) != len(PROMPTS)
            or not all(case["passed"] is True for case in cases)):
        raise ValueError("original GDN gate did not pass")
    records = scheduled_steps(log.decode().splitlines(), receipt["cache_block_tokens"],
                              receipt["prefill_budget"], len(cases))
    print(json.dumps({"receipt_sha256": hashlib.sha256(raw).hexdigest(),
                      "log_sha256": hashlib.sha256(log).hexdigest(),
                      "scheduled": records}, indent=2))


if __name__ == "__main__":
    main()
