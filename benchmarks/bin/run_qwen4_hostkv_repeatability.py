"""Run strict concurrent device and host prefix replays on a loopback server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from threading import Barrier, Event, Thread
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

from check_qwen4_host_kv_retention import metric, post, tokenize
from check_qwen4_hostkv_repeatability import analyze

def complete(args, ids, salt):
    scoped = getattr(args, "graph_owners", {})
    request_id = scoped.get((salt, len(ids)), f"phase2-trace-{salt}-{len(ids)}")
    out = post(args.endpoint, "/v1/completions", {
        "model": args.model, "prompt": ids, "cache_salt": salt,
        "request_id": request_id, "temperature": 0,
        "max_tokens": 12, "return_token_ids": True, "seed": 17, "logprobs": 5,
    })
    choice = out["choices"][0]
    usage = out["usage"]
    assert usage["prompt_tokens"] == len(ids)
    assert len(choice["token_ids"]) == usage["completion_tokens"] > 0
    return {"request_id": request_id, "ids": choice["token_ids"], "text": choice["text"], "finish": choice["finish_reason"],
            "logprobs": choice["logprobs"], "cached": usage["prompt_tokens_details"]["cached_tokens"]}

def reset(endpoint, external):
    route = "/reset_prefix_cache?reset_running_requests=false&reset_external=" + str(external).lower()
    for _ in range(40):
        if post(endpoint, route, {})["success"]:
            return
        time.sleep(0.5)
    raise RuntimeError("prefix reset never completed")

def submit_pair(args, variants, salts, first_index):
    start = Barrier(2)
    finish = Event()
    running = []
    errors = []
    def sample():
        while not finish.is_set():
            try:
                with urlopen(args.endpoint + "/metrics", timeout=3) as response:
                    line = re.search(r"^vllm:num_requests_running\{[^}]*\}\s+(\S+)",
                                     response.read().decode(), re.MULTILINE)
                    if line:
                        running.append(int(float(line[1])))
            except OSError as exc:
                errors.append(str(exc))
            finish.wait(0.05)
    def call(pair):
        start.wait(timeout=10)
        index, ids, salt = pair
        if index != first_index:
            time.sleep(args.arrival_gap_ms / 1000)
        return complete(args, ids, salt)
    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(call, zip(range(2), variants, salts, strict=True)))
    finally:
        finish.set()
        sampler.join(timeout=4)
    return results, max(running, default=0), errors

def wave_salts(nonce, arm, repeat):
    return [f"resume-ab-{nonce}-{arm}-{repeat}-{i}" for i in range(2)]


def build_graph_scope(variants, arms, repeats, nonce):
    owners = {}
    plan = {}
    for repeat in range(repeats):
        for arm in arms:
            for salt, ids in zip(wave_salts(nonce, arm, repeat), variants, strict=True):
                owner = "ie024-cache-" + sha256(salt.encode()).hexdigest()[:24]
                owners[salt, len(ids)] = owner
                plan[owner] = [len(ids), len(ids) + 15]
    return owners, plan


def graph_scope_gate(directory, owners):
    frames = []
    for rank in range(2):
        path = directory / f"ie023-natural-rank{rank}.jsonl"
        frames.append([json.loads(line) for line in path.read_text().splitlines()] if path.exists() else [])
    selected = set()
    for frame in frames[0]:
        rows = [owner for owner, _, position, start, end in frame["rows"] if start <= position <= end]
        if len(rows) != frame["selected"]:
            raise ValueError("projection mask count did not match owned positions")
        if frame["graph_mode"] == "FULL":
            selected.update(rows)
    expected = set(owners)
    return dict(exact_rank_frames=frames[0] == frames[1], expected_owners=len(expected),
                full_graph_owners=len(selected & expected),
                passed=frames[0] == frames[1] and selected == expected)


def wave(args, prefix, variants, arm, repeat, nonce):
    salts = wave_salts(nonce, arm, repeat)
    reset(args.endpoint, external=True)
    primers = [complete(args, prefix, salt) for salt in salts]
    if arm.startswith("host"):
        reset(args.endpoint, external=False)
    before = metric(args.endpoint)
    first_index = int(repeat % 2 == 1 and arm.endswith("-b"))
    outputs, peak, errors = submit_pair(args, variants, salts, first_index)
    after = metric(args.endpoint)
    return {"arm": arm, "repeat": repeat, "peak_request_count": peak, "sample_errors": errors,
            "outputs": outputs, "arrival_first_index": first_index, "primer_ids": [row["ids"] for row in primers],
            "external_hits": after["external_hits"] - before["external_hits"],
            "load_bytes": after["loads"] - before["loads"],
            "preemptions": after["preemptions"] - before["preemptions"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18746")
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", default=4, type=int)
    parser.add_argument("--arrival-gap-ms", default=25, type=int,
                        help="Delay the second request to exercise arrival order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-only", action="store_true")
    parser.add_argument("--compare-to", type=Path, help="Matched device-only target receipt")
    parser.add_argument("--execution-sha256", help="Hash of the exact execution manifest")
    parser.add_argument("--capture-prompts", action="store_true",
                        help="Save exact prompt tokens in the private failure witness")
    parser.add_argument("--graph-scope-dir", type=Path,
                        help="Guarded runtime capture directory for a bounded graph-restore probe")
    args = parser.parse_args()
    if args.graph_scope_dir and (args.device_only or args.repeats != 2):
        parser.error("graph restore scope requires both cache modes and exactly two repeats")
    if args.device_only and not args.execution_sha256:
        parser.error("--device-only requires an execution fingerprint for failure witnesses")
    if args.compare_to and not args.device_only:
        parser.error("--compare-to is only supported with --device-only")
    if args.capture_prompts and not args.device_only:
        parser.error("--capture-prompts requires --device-only")
    args.endpoint = args.endpoint.rstrip("/")
    if urlsplit(args.endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Use an isolated loopback server")
    if args.arrival_gap_ms < 0:
        parser.error("Arrival gap must be non-negative")
    if args.repeats < 2:
        parser.error("At least two repeats are required to cover both arrival orders")
    if args.output.exists():
        parser.error("Provide a new receipt path")

    source = "\n".join(
        f"public sealed record WorkItem{i}(Guid Key, string Summary, DateTimeOffset Timestamp);"
        for i in range(900)
    )
    prefix = tokenize(args.endpoint, args.model, "Review this C# API.\n" + source)[:12288]
    if len(prefix) != 12288:
        raise ValueError("Tokenizer did not produce the expected prompt length")
    variants = [
        prefix + tokenize(args.endpoint, args.model, f"\nAnswer using only the exact identifier {word}.")
        for word in ("Key", "Timestamp")
    ]
    nonce = time.monotonic_ns()
    arms = ("device-a", "device-b") if args.device_only else ("device-a", "host-a", "device-b", "host-b")
    if args.graph_scope_dir:
        args.graph_owners, plan = build_graph_scope(variants, arms, args.repeats, nonce)
        with (args.graph_scope_dir / "ie024-graph-scope.json").open("x") as stream:
            json.dump(plan, stream)
    waves = []
    with args.output.open("x") as receipt:
        for repeat in range(args.repeats):
            for arm in (reversed(arms) if repeat % 2 else arms):
                row = wave(args, prefix, variants, arm, repeat, nonce)
                row["arrival_gap_ms"] = args.arrival_gap_ms
                waves.append(row)
                print(json.dumps(row), file=receipt, flush=True)
    verdict = analyze(waves, device_pair_only=args.device_only)
    print(json.dumps(verdict, indent=2))
    passed = all(
        row["valid_controls"] and all(w["exact"] for pair in row["comparisons"] for w in pair["witnesses"])
        for row in verdict
    )
    if args.graph_scope_dir:
        graph_gate = graph_scope_gate(args.graph_scope_dir, args.graph_owners.values())
        print(json.dumps({"graph_scope": graph_gate}))
        passed = passed and graph_gate["passed"]
    if not args.device_only or not all(row["valid_controls"] for row in verdict):
        return int(not passed)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conformance" / "src"))
    from qwen_r9700_lab.diagnostic_contract import digest, seal, write_private
    from qwen_r9700_lab.natural_failure import build_witness

    witness = build_witness(args.compare_to or args.output, args.output, args.execution_sha256,
                            include_cross_mode=args.compare_to is not None)
    if not witness["failures"]:
        return int(not passed)
    witness.pop("sha256")
    witness["fixture"] = {
        "model": args.model, "seed": 17, "temperature": 0, "max_tokens": 12,
        "arrival_gap_ms": args.arrival_gap_ms, "repeats": args.repeats,
        "primer_token_sha256": digest(prefix),
        "prompt_sha256": [digest(ids) for ids in variants],
    }
    if args.capture_prompts:
        witness["prompt_ids"] = {"primer": prefix, "peers": variants}
        witness["coverage"]["canonical_prompt_ids"] = True
    witness["replay_argv"] = [
        "python3", "benchmarks/bin/run_qwen4_hostkv_repeatability.py",
        "--endpoint", args.endpoint, "--model", args.model, "--device-only",
        "--repeats", str(args.repeats), "--arrival-gap-ms", str(args.arrival_gap_ms),
        "--execution-sha256", args.execution_sha256, "--output", "NEW_RECEIPT.jsonl",
        *(["--compare-to", str(args.compare_to)] if args.compare_to else []),
    ]
    path = args.output.with_suffix(".failure.json")
    write_private(path, seal(witness))
    print(json.dumps({"failure_witness": str(path), "failures": len(witness["failures"])}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
