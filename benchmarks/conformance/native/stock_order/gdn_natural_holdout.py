"""Run and compare a bounded, fresh two-owner GDN serving holdout."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_hex
from time import monotonic

from check_qwen4_host_kv_retention import tokenize
from run_kv_offload_restore_gate import request_json
from qwen_r9700_lab.natural_telemetry import require_emitted_coverage

SERVER = "http://127.0.0.1:18746"
MODEL = "qwen4-fp8-control"
PAIRS = (
    ("Write a C# method that inserts a timer job into a sorted queue. Begin directly with code.",
     "Explain why a database unique constraint is needed even if the caller validates field uniqueness."),
    ("An API returns transient HTTP 503. Write a short backoff function in Python with bounded retries.",
     "We keep a read lock while awaiting a remote API. Explain the concurrency hazard and a safer order."),
    ("Describe an efficient algorithm to detect cycles in a directed dependency graph. Start with the algorithm.",
     "Write the SQL statement to count distinct session IDs by day from events(session_id, created_at)."),
)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rows(path):
    if not path.exists():
        raise ValueError(f"missing scoped receipt: {path.name}")
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def eligible_frames(location):
    frames = [rows(location / f"ie023-natural-rank{rank}.jsonl") for rank in (0, 1)]
    if frames[0] != frames[1]:
        raise ValueError("held-out graph ownership differed across ranks")
    eligible = [frame for frame in frames[0] if frame["graph_mode"] == "FULL"
                and frame["batch"] in (4, 8) and frame["selected"] == frame["batch"]]
    if not eligible:
        raise ValueError("no fully owned verifier graph observed")
    return eligible


def capture(root):
    location = root / "captures"
    marker = location / "ie024-graph-scope.json"
    admission = location / "ie024-paired-admission.json"
    requests = [[(f"ie023-{token_hex(16)}", tokenize(SERVER, MODEL, prompt)) for prompt in pair]
                for pair in PAIRS]
    plan = {owner: [len(tokens), len(tokens) + 28] for pair in requests for owner, tokens in pair}

    def complete(item):
        owner, tokens = item
        body = dict(model=MODEL, prompt=tokens, temperature=0, seed=20261207,
                    max_tokens=24, logprobs=5, return_token_ids=True,
                    request_id=owner, cache_salt=owner)
        response = request_json("POST", SERVER + "/v1/completions", body, timeout=45)
        choice, = response["choices"]
        if not choice.get("token_ids") or not choice.get("logprobs") or not choice.get("finish_reason"):
            raise ValueError("incomplete natural verifier response")
        return dict(owner=owner, prompt=digest(tokens), tokens=choice["token_ids"],
                    wire=digest(dict(text=choice["text"], logprobs=choice["logprobs"])),
                    finish=choice["finish_reason"], usage=response["usage"])

    results = []
    with marker.open("x") as out:
        json.dump(plan, out)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for pair in requests:
                with admission.open("x") as out:
                    json.dump([owner for owner, _ in pair], out)
                try:
                    start = monotonic()
                    output = list(pool.map(complete, pair))
                    results.append(dict(elapsed_s=monotonic() - start, responses=output))
                finally:
                    admission.unlink()
    finally:
        marker.unlink()

    # Workers can publish the last verifier audit after the HTTP response.
    # The comparison reads the completed frame journals after service shutdown.
    (root / "gdn-natural.json").write_text(json.dumps(dict(pairs=results), indent=2) + "\n")


def compare_raw(control, trial, baseline, active):
    report = []
    for name, rank in (("logits", 0), ("head", 0), ("head", 1)):
        filename = f"gdn-natural-{name}-rank{rank}.jsonl"
        stock, candidate = [rows(root / "evidence" / filename) for root in (control, trial)]
        for index, (pair_a, pair_b) in enumerate(zip(baseline["pairs"], active["pairs"], strict=True)):
            for peer, (a, b) in enumerate(zip(pair_a["responses"], pair_b["responses"], strict=True)):
                normalized, emitted_coverage = [], []
                for response, data in ((a, stock), (b, candidate)):
                    owned = [{k: v for k, v in row.items() if k != "owner"}
                             for row in data if row["owner"] == response["owner"]]
                    emitted_coverage.append(require_emitted_coverage(response, owned))
                    normalized.append(owned)
                report.append(dict(pair=index, peer=peer, stream=name, rank=rank,
                                   control_rows=len(normalized[0]), trial_rows=len(normalized[1]),
                                   emitted_coverage=emitted_coverage,
                                   exact=normalized[0] == normalized[1]))
    return report


def compare(control, trial, sites, raw=False):
    baseline, active = [json.loads((root / "gdn-natural.json").read_text()) for root in (control, trial)]
    control_widths, active_widths = ([frame["batch"] for frame in eligible_frames(root / "captures")]
                                     for root in (control, trial))
    audits = [rows(trial / "captures" / f"gdn-verifier-graph-trial-rank{rank}.jsonl") for rank in (0, 1)]
    if audits[0] != audits[1] or [row["batch"] for row in audits[0]] != active_widths:
        raise ValueError("candidate audit did not cover the fully owned native graph frames")
    if any(row["sites"] != sorted(sites) or row["graph_mode"] != "FULL" for row in audits[0]):
        raise ValueError("held-out serving dispatch missed a sealed GDN site")
    comparisons = []
    for index, (before, after) in enumerate(zip(baseline["pairs"], active["pairs"], strict=True)):
        exact = []
        for a, b in zip(before["responses"], after["responses"], strict=True):
            if a["prompt"] != b["prompt"]:
                raise ValueError("held-out prompts drifted")
            exact.append({key: a[key] == b[key] for key in ("tokens", "wire", "finish", "usage")})
        comparisons.append(dict(pair=index, exact=exact, control_wall_seconds=before["elapsed_s"],
                                trial_wall_seconds=after["elapsed_s"]))
    raw_parity = compare_raw(control, trial, baseline, active) if raw else []
    return dict(exact=all(all(row.values()) for item in comparisons for row in item["exact"]),
                raw_exact=all(entry["exact"] for entry in raw_parity) if raw else None,
                raw_comparisons=raw_parity,
                comparisons=comparisons, control_widths=control_widths, trial_widths=active_widths,
                graph_widths_exact=control_widths == active_widths, audited_sites=sites)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture")
    cap.add_argument("root", type=Path)
    comp = commands.add_parser("compare")
    comp.add_argument("control", type=Path)
    comp.add_argument("trial", type=Path)
    comp.add_argument("--sites", type=int, nargs="+", required=True)
    comp.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.root)
    else:
        print(json.dumps(compare(args.control, args.trial, args.sites, raw=args.raw), indent=2))
