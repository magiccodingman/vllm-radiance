"""Compare native raw logits over a shared sealed token trajectory."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

from check_qwen4_packaged_natural import BASE, MODEL, TASKS, request
from qwen_r9700_lab.diagnostic_contract import authenticate, private_json, seal, write_private
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.qwen4_forced_worker import diagnostic_request_key, native_logit_observations

REQUEST_ID = "ie004-5f83058d17d141d1"
PAIR_ID = "ie004-pair-0c19a607b1f247a2"
LENGTH = 16


def complete(prefix, **options):
    payload = dict(model=MODEL, prompt=prefix, temperature=0, max_tokens=LENGTH, ignore_eos=True,
                   return_token_ids=True, **options)
    with request("/v1/completions", payload) as reply:
        response = json.load(reply)
    choice, = response["choices"]
    if len(choice["token_ids"]) != LENGTH or choice["finish_reason"] != "length":
        raise ValueError("Incomplete fixed-history completion")
    return choice["token_ids"]


def await_drained_scores(path):
    pattern = re.compile(r"^vllm:num_requests_(running|waiting)(?:\{[^}]*\})? (\S+)")
    deadline = time.monotonic() + 25
    previous = None
    while time.monotonic() < deadline:
        with urlopen(f"{BASE}/metrics", timeout=3) as response:
            metrics = [m.groups() for line in response.read().decode().splitlines()
                       if (m := pattern.match(line))]
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        if {name for name, _ in metrics} == {"running", "waiting"} and all(
            float(value) == 0.0 for _, value in metrics
        ):
            if signature == previous:
                return
            previous = signature
        else:
            previous = None
        time.sleep(0.2)
    raise ValueError("Prepared-head bracket did not reach a drained request boundary")


def install_worker_plan(source, evidence, request_id):
    worker_plan = evidence.parent / "forced-history" / (request_id.removeprefix("ie004-") + ".json")
    subprocess.run(["sudo", "-n", "install", "-m", "0600", "-o", "0", "-g", "0",
                    "--", str(source), str(worker_plan)], check=True)


def capture_peer_bracket(mode, history, focal_plan, peer_plan, evidence, *, capture_mixed=False, trace_pair=False):
    stored = private_json(peer_plan)
    authenticate(stored)
    peer = ForcedHistory(tuple(stored["prefix"]), tuple(stored["suffix"]))
    if peer.sha256 == history.sha256:
        raise ValueError("Paired prepared head requires a disjoint peer history")
    focal_id, peer_id = (f"{PAIR_ID}-{i}" for i in (0, 1))
    install_worker_plan(focal_plan, evidence, focal_id)
    install_worker_plan(peer_plan, evidence, peer_id)
    plans = {focal_id: history, peer_id: peer}
    raw = evidence / "raw-logits.jsonl"

    def pair():
        payload = dict(model=MODEL, prompt=[list(plan.prefix) for plan in plans.values()],
                       temperature=0, max_tokens=LENGTH, ignore_eos=True,
                       return_token_ids=True, request_id=PAIR_ID)
        with request("/v1/completions", payload) as reply:
            options = json.load(reply)["choices"]
        choices = {choice["index"]: choice for choice in options}
        if len(options) != 2 or set(choices) != {0, 1}:
            raise ValueError("Paired completion did not return both prompt indices")
        for index, plan in enumerate(plans.values()):
            choice = choices[index]
            if choice["token_ids"] != list(plan.suffix[:LENGTH]) or choice["finish_reason"] != "length":
                raise ValueError("Paired verifier changed the committed token history")
        await_drained_scores(raw)
        events = {key: [] for key in plans}
        for line in raw.read_text().splitlines():
            row = json.loads(line)
            key = "ie004-" + (diagnostic_request_key(row["request"]) or "")
            if key not in events:
                raise ValueError("Unexpected request in the paired score capture")
            events[key].append(row)
        return {
            request_id: assess_records(mode, plan, events[request_id], request_id)
            for request_id, plan in plans.items()
        }

    if trace_pair:
        trace_marker = evidence / "first-decode-enabled"
        (evidence / "first-decode-history").write_text(history.sha256 + "\n")
        (evidence / "first-decode-head-enabled").touch(exist_ok=False)
        trace_marker.touch(exist_ok=False)
        try:
            tokens = complete(list(history.prefix), request_id=REQUEST_ID)
            if tokens != list(history.suffix[:LENGTH]):
                raise ValueError("Solo trace did not preserve the sealed history")
            await_drained_scores(raw)
            solo = assess_capture(mode, history, evidence)
            raw.rename(evidence / "raw-solo.jsonl")
            # Worker-owned receipts are atomically renamed by the directory owner.
            for pattern in ("first-decode*-rank-*.json", "first-decode-qkv*-rank-*.pt"):
                for file in evidence.glob(pattern):
                    file.rename(file.with_name("solo-" + file.name))
        finally:
            trace_marker.unlink()
        before = pair()
        raw.rename(evidence / "raw-stock-before.jsonl")
        trace_marker.touch(exist_ok=False)
        try:
            traced = pair()
        finally:
            trace_marker.unlink()
        raw.rename(evidence / "raw-traced.jsonl")
        after = pair()
        raw.rename(evidence / "raw-stock-after.jsonl")
        if (evidence / "first-decode-qkv-causal").is_file():
            if before != after or traced[peer_id] != before[peer_id]:
                raise ValueError("QKV intervention failed the stock bracket or peer preservation")
        elif not before == traced == after:
            raise ValueError("Passive paired trace changed measured stock logits or geometry")
        write_private(evidence / "peer-bracket.json", dict(before=before, prepared=traced, after=after))
        write_private(evidence / "solo-trace-score.json", solo)
        return traced[focal_id]

    before = pair()
    raw.rename(evidence / "raw-stock-before.jsonl")
    marker = evidence / "prepared-head-enabled"
    marker.touch(exist_ok=False)
    capture_marker = evidence / "prepared-head-capture-enabled"
    if capture_mixed:
        capture_marker.touch(exist_ok=False)
    try:
        candidate = pair()
    finally:
        marker.unlink()
        if capture_mixed:
            capture_marker.unlink()
    raw.rename(evidence / "raw-prepared.jsonl")
    after = pair()
    raw.rename(evidence / "raw-stock-after.jsonl")
    if before != after:
        raise ValueError("Paired stock phase did not reproduce both owners and geometries")
    if candidate[peer_id] != before[peer_id]:
        raise ValueError("Prepared focal intervention changed the live peer scores or geometry")
    if capture_mixed and candidate != before:
        raise ValueError("The passive mixed operand capture changed the stock scores")
    write_private(evidence / "peer-bracket.json", dict(before=before, prepared=candidate, after=after))
    return candidate[focal_id]


def run(mode, shared, evidence, *, trace_first_decode=False, trace_head=False, capture_operands=False,
        score_window=False, prepared_head=False, prepared_bracket=False, seed_task=None, peer_plan=None, capture_mixed=False, trace_pair=False):
    plan_path = shared / "5f83058d17d141d1.json"
    if seed_task is not None and mode != "target-only":
        raise ValueError("Only the target-only control may seed a new held-out history")
    if mode == "target-only" and not plan_path.exists():
        prompt = TASKS[seed_task or "csharp-first-duplicate"][0]
        with request("/tokenize", dict(model=MODEL, prompt=prompt, add_special_tokens=False)) as reply:
            prefix = json.load(reply)["tokens"]
        suffix = complete(prefix)
        plan = dict(prefix=prefix, suffix=suffix + [suffix[-1]] * 8)
        if seed_task is not None:
            plan["seed_task"] = seed_task
        write_private(plan_path, seal(plan))
    stored = private_json(plan_path)
    authenticate(stored)
    if seed_task is not None and stored.get("seed_task") != seed_task:
        raise ValueError("The sealed plan belongs to another fixture")
    history = ForcedHistory(tuple(stored["prefix"]), tuple(stored["suffix"]))
    # Container and host readers have different UIDs.
    install_worker_plan(plan_path, evidence, REQUEST_ID)
    (evidence / "raw-enabled").touch(exist_ok=False)
    if trace_first_decode or trace_head or capture_operands:
        (evidence / "first-decode-enabled").touch(exist_ok=False)
    if trace_head or capture_operands:
        (evidence / "first-decode-head-enabled").touch(exist_ok=False)
    if capture_operands:
        (evidence / "first-decode-operands-enabled").touch(exist_ok=False)
    if score_window:
        (evidence / "score-window-enabled").touch(exist_ok=False)

    if peer_plan is not None:
        return capture_peer_bracket(mode, history, plan_path, peer_plan, evidence, capture_mixed=capture_mixed, trace_pair=trace_pair)

    def capture():
        started = time.perf_counter()
        tokens = complete(list(history.prefix), request_id=REQUEST_ID)
        wall_ms = (time.perf_counter() - started) * 1000
        if tokens != list(history.suffix[:LENGTH]):
            raise ValueError("Native commit diverged from the fixed token history")
        if prepared_bracket:
            await_drained_scores(evidence / "raw-logits.jsonl")
        return assess_capture(mode, history, evidence), wall_ms

    if prepared_bracket:
        if trace_first_decode or trace_head or capture_operands or score_window or prepared_head:
            raise ValueError("Stock bracket requires its exclusive prepared-head mode")
        raw = evidence / "raw-logits.jsonl"
        stock_before, before_ms = capture()
        raw.rename(evidence / "raw-stock-before.jsonl")
        marker = evidence / "prepared-head-enabled"
        marker.touch(exist_ok=False)
        try:
            candidate, candidate_ms = capture()
        finally:
            marker.unlink()
        raw.rename(evidence / "raw-prepared.jsonl")
        stock_after, after_ms = capture()
        raw.rename(evidence / "raw-stock-after.jsonl")
        if stock_after != stock_before:
            raise ValueError("Stock scores did not repeat around the prepared-head trial")
        write_private(evidence / "stock-bracket.json", dict(
            before=stock_before, after=stock_after,
            completion_wall_ms=dict(stock_before=before_ms, prepared=candidate_ms, stock_after=after_ms),
        ))
        return candidate
    if prepared_head:
        (evidence / "prepared-head-enabled").touch(exist_ok=False)
    return capture()[0]


def assess_capture(mode, history, evidence):
    records = [json.loads(line) for line in (evidence / "raw-logits.jsonl").read_text().splitlines()]
    return assess_records(mode, history, records, REQUEST_ID)


def assess_records(mode, history, records, request_id):
    requests = {row["request"] for row in records}
    if len(requests) != 1 or diagnostic_request_key(requests.pop()) != request_id.removeprefix("ie004-"):
        raise ValueError("Foreign request entered raw capture")
    serial = mode in ("target-only", "mtp0")
    if serial and any(row["native_rows_for_request"] != 1 for row in records):
        raise ValueError("Target-only run was not the serial control")
    if not serial and not any(row["native_rows_for_request"] > 1 for row in records):
        raise ValueError("Speculative arm did not execute multi-row verification")
    if mode == "mtp1" and max(row["native_rows_for_request"] for row in records) != 2:
        raise ValueError("Width-one MTP did not execute exactly two verification rows")
    observations = native_logit_observations(records, history, LENGTH)
    by_position = {row["position"]: row for row in records}
    fields = ("position", "native_rows_for_request", "dtype", "sha256")
    if request_id.startswith("ie004-pair-"):
        fields += ("native_batch_rows", "native_row_index")
    return dict(mode=mode, history_sha256=history.sha256, committed=LENGTH,
                rows=[{key: by_position[row.position][key] for key in fields} for row in observations])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("target-only", "dflash", "mtp", "mtp1", "mtp0"))
    for name in ("shared", "evidence", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trace-first-decode", action="store_true")
    parser.add_argument("--trace-first-decode-head", action="store_true")
    parser.add_argument("--trace-first-decode-operands", action="store_true")
    parser.add_argument("--capture-score-window", action="store_true")
    parser.add_argument("--prepared-exact-head", action="store_true")
    parser.add_argument("--prepared-exact-bracket", action="store_true")
    parser.add_argument("--seed-task", choices=tuple(TASKS))
    parser.add_argument("--peer-plan", type=Path)
    parser.add_argument("--capture-mixed-operands", action="store_true")
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--trace-pair", action="store_true")
    trace.add_argument("--trace-pair-block3", action="store_true")
    trace.add_argument("--capture-pair-qkv", action="store_true")
    args = parser.parse_args()
    if args.trace_pair_block3 or args.capture_pair_qkv:
        (args.evidence / "first-decode-block3-enabled").touch(exist_ok=False)
    if args.capture_pair_qkv:
        (args.evidence / "first-decode-qkv-enabled").touch(exist_ok=False)
    report = run(args.mode, args.shared, args.evidence,
                 trace_first_decode=args.trace_first_decode, trace_head=args.trace_first_decode_head,
                 capture_operands=args.trace_first_decode_operands, score_window=args.capture_score_window,
                 prepared_head=args.prepared_exact_head, prepared_bracket=args.prepared_exact_bracket,
                 seed_task=args.seed_task, peer_plan=args.peer_plan, capture_mixed=args.capture_mixed_operands,
                 trace_pair=args.trace_pair or args.trace_pair_block3 or args.capture_pair_qkv)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
