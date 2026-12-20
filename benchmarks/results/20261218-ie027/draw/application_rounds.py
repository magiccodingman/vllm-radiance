"""Compare serial draft rounds across three pinned application launches."""
import hashlib
import json
from pathlib import Path


def metrics(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith("vllm:") and "{" in line:
            name = line.split("{")[0][5:]
            rows[name] = rows.get(name, 0) + float(line.split()[-1])
    return rows


def measure(path):
    launch = path.parent.name
    before, after = [metrics(path / name) for name in ("before", "metrics")]
    def delta(key):
        return after[key] - before[key]
    rounds = delta("spec_decode_num_drafts_total")
    proposed = delta("spec_decode_num_draft_tokens_total")
    accepted = delta("spec_decode_num_accepted_tokens_total")
    decode = delta("request_decode_time_seconds_sum")
    if proposed != 3 * rounds or delta("num_preemptions_total") != 0:
        raise ValueError(launch)
    config = hashlib.sha256()
    for file in ("../gate/smoke.py", "candidate.env", "cpu.max", "compose.yml",
                 "compose.ie027-joint.yml", "compose.ie027-period.yml", "compose.ie027-four-core.yml"):
        config.update((path / file).read_bytes().replace(launch.encode(), b"SESSION"))
    return dict(launch=launch, config_hash=config.hexdigest(),
                smoke_tokens=before["generation_tokens_total"],
                smoke_rounds=before["spec_decode_num_drafts_total"],
                smoke_accepted=before["spec_decode_num_accepted_tokens_total"],
                smoke_decode_s=before["request_decode_time_seconds_sum"],
                generated=delta("generation_tokens_total"), rounds=rounds, proposed=proposed,
                accepted=accepted, decode_s=decode, amortized_ms=1000 * decode / rounds)


if __name__ == "__main__":
    rows = [measure(Path(d) / "draft") for d in (
        "ie027-appresume-SkM6pYgS", "ie027-boundary-UVElQczj", "ie027-appbudget-BSVALWxb")]
    if len({r["config_hash"] for r in rows}) != 1:
        raise ValueError("unmatched launch configuration")
    print(json.dumps(rows, indent=2))
