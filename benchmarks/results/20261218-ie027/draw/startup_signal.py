"""Read archived IE027 serial application metrics. Informational only."""
import hashlib
import json
import math
import sys
from pathlib import Path

SMOKE_SHA = "b733ce79051d181defc672da061d480c5f1df464562a4865c665c16598473fb5"
COUNTS = {
    "prompt_tokens_total": 269,
    "generation_tokens_total": 191,
    "request_decode_time_seconds_count": 4,
    "spec_decode_num_drafts_total": 64,
    "spec_decode_num_draft_tokens_total": 192,
    "spec_decode_num_accepted_tokens_total": 132,
    "num_preemptions_total": 0,
}
SECONDS = "request_decode_time_seconds_sum"


def read(path):
    values = {}
    for line in path.read_text().splitlines():
        name, sep, rest = line.partition("{")
        key = name.removeprefix("vllm:")
        if not sep or not name.startswith("vllm:") or key not in (*COUNTS, SECONDS):
            continue
        labels, value = rest.split("}", 1)
        if key in values or set(labels.split(",")) != {'engine="0"', 'model_name="qwen4-dev"'}:
            raise ValueError(f"unexpected series in {path}: {key}")
        values[key] = float(value)
        if not math.isfinite(values[key]) or values[key] < 0:
            raise ValueError(key)
    return values


def observe(d):
    if hashlib.sha256((d.parent / "gate/smoke.py").read_bytes()).hexdigest() != SMOKE_SHA:
        raise ValueError("different smoke script")
    start = read(d / "before")
    if any(start.get(k) != v for k, v in COUNTS.items()) or start[SECONDS] <= 0:
        raise ValueError(f"unmatched startup in {d}")
    result = dict(run=str(d), smoke_s=start[SECONDS], slow_start_signal=start[SECONDS] >= 2)
    if (d / "metrics").exists():
        end = read(d / "metrics")
        delta = {k: end[k] - v for k, v in start.items()}
        rounds = delta["spec_decode_num_drafts_total"]
        if (min(delta.values()) < 0 or delta["num_preemptions_total"] or rounds <= 0
                or delta["spec_decode_num_draft_tokens_total"] != 3 * rounds or not delta[SECONDS]):
            raise ValueError(f"invalid window in {d}")
        result.update(rounds=rounds, ms_per_round=1000 * delta[SECONDS] / rounds)
    return result


if __name__ == "__main__":
    print(json.dumps([observe(Path(p)) for p in sys.argv[1:]], indent=2))
