#!/usr/bin/env python3
"""Measure one exact-token serving wave (uncached by default) on an isolated endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import re
from statistics import median
from threading import Barrier, Event, Thread
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def post(base, route, payload, timeout=180):
    request = Request(base + route, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    try:
        return urlopen(request, timeout=timeout)
    except HTTPError as error:
        raise RuntimeError(f"{route} HTTP {error.code}: {error.read(4096).decode()}") from error


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def tokenize(args, prompt):
    with post(args.endpoint, "/tokenize", {
        "model": args.model, "prompt": prompt, "add_special_tokens": False,
    }) as response:
        return json.load(response)["tokens"]


def make_prompts(args):
    prefixes = [
        tokenize(args, f"{index + 1}. Review the C# records and propose a generic replacement.\n")
        for index in range(args.concurrency)
    ]
    if len({tuple(prefix) for prefix in prefixes}) != len(prefixes):
        raise ValueError("Tokenizer produced duplicate independent request prefixes")
    body = []
    offset = 0
    while len(body) < args.input_tokens:
        records = "\n".join(
            f"public sealed record Message{i}(Guid Id, string Value, DateTimeOffset CreatedAt);"
            for i in range(offset, offset + 256)
        )
        chunk = tokenize(args, "\n" + records)
        if not chunk:
            raise ValueError("Tokenizer returned an empty source chunk")
        body.extend(chunk)
        offset += 256
    return [(prefix + body)[:args.input_tokens] for prefix in prefixes]


def prompt_batch(args):
    if args.replay_prompts is None:
        prompts = make_prompts(args)
    else:
        bundle = json.loads(args.replay_prompts.read_text())
        if bundle.get("schema") != 1 or bundle.get("input_tokens") != args.input_tokens:
            raise ValueError("Prompt bundle schema or token length differs from this run")
        prompts = bundle["prompts"]
        if len(prompts) < args.concurrency:
            raise ValueError("Prompt bundle has fewer prompts than the requested concurrency")
        prompts = prompts[:args.concurrency]
        if any(len(ids) != args.input_tokens or any(type(x) is not int or x < 0 for x in ids)
               for ids in prompts):
            raise ValueError("Prompt bundle contains invalid token IDs or token lengths")
        if [token_hash(ids) for ids in prompts] != bundle["sha256"][:args.concurrency]:
            raise ValueError("Prompt bundle fingerprints do not match its token IDs")
    if args.save_prompts is not None:
        with args.save_prompts.open("x") as stream:
            json.dump({
                "schema": 1, "producer_model": args.model, "input_tokens": args.input_tokens,
                "sha256": [token_hash(ids) for ids in prompts], "prompts": prompts,
            }, stream, separators=(",", ":"))
            stream.write("\n")
    return prompts


def stream_overlap(requests):
    """Wall time with N open first-to-last token intervals, including stalls."""
    if any("error" in row for row in requests):
        return None
    events = []
    for row in requests:
        start = row["submitted_s"]
        chunks = row["chunks"]
        events.extend(((start + chunks[0][0], 1), (start + chunks[-1][0], -1)))
    durations = {}
    previous = 0.0
    active = 0
    for t, change in sorted(events):
        if active and t > previous:
            durations[active] = durations.get(active, 0.0) + t - previous
        previous = t
        active += change
    return durations


def measure(args, index, ids, barrier, epoch):
    started = None
    chunks = []
    output = []
    usage = finish = None
    done = False
    try:
        barrier.wait(timeout=20)
        started = time.monotonic()
        with post(args.endpoint, "/v1/completions", {
            "model": args.model, "prompt": ids, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True,
            "temperature": 0, "max_tokens": args.output_tokens, "ignore_eos": True,
            "cache_salt": args.salt,
        }, timeout=args.request_timeout) as response:
            for line in response:
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                if line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    usage = event.get("usage") or usage
                    for choice in event["choices"]:
                        finish = choice.get("finish_reason") or finish
                        generated = choice.get("token_ids") or []
                        if generated:
                            chunks.append((time.monotonic() - started, len(generated)))
                            output.extend(generated)
        expected_cache = getattr(args, "expected_cached_tokens", 0)
        if (not done or not chunks or not usage or finish != "length"
                or usage["prompt_tokens"] != len(ids)
                or usage["completion_tokens"] != len(output)
                or len(output) != args.output_tokens
                or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) != expected_cache):
            raise ValueError(f"Unexpected stream accounting: done={done}, finish={finish}, usage={usage}")
        ttft, first_tokens = chunks[0]
        decode_time = chunks[-1][0] - ttft
        return {
            "request": index, "prompt_ids_sha256": token_hash(ids),
            "submitted_s": started - epoch[0],
            "output_ids_sha256": token_hash(output), "usage": usage, "finish_reason": finish,
            "ttft_s": ttft, "decode_tps": (len(output) - first_tokens) / decode_time if decode_time else None,
            "chunks": chunks,
        }
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        return {
            "request": index, "prompt_ids_sha256": token_hash(ids),
            "error": str(error), "error_type": type(error).__name__,
            "elapsed_s": time.monotonic() - started if started is not None else None,
            "received_output_tokens": len(output),
        }


def kv_fraction(metrics):
    """Report the busiest engine. Missing KV telemetry is distinct from idle."""
    pattern = r"^vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+(\S+)"
    readings = [float(x) for x in re.findall(pattern, metrics, re.M)]
    if any(not 0 <= x <= 1 for x in readings):
        raise ValueError("Invalid KV cache fraction")
    return max(readings, default=None)


def sample_scheduler(endpoint, stop, samples, errors):
    pattern = r"^vllm:num_requests_(running|waiting)(?:\{[^}]*\})?\s+(\S+)"
    while not stop.is_set():
        try:
            with urlopen(endpoint + "/metrics", timeout=3) as response:
                metrics = response.read().decode()
            pairs = re.findall(pattern, metrics, re.M)
            if {key for key, _ in pairs} != {"running", "waiting"}:
                raise ValueError("Scheduler metrics are missing")
            sample = {key: sum(float(value) for metric, value in pairs if metric == key)
                      for key in ("running", "waiting")}
            sample["kv_fraction"] = kv_fraction(metrics)
            samples.append(sample)
        except (OSError, ValueError) as error:
            errors.append(str(error))
        stop.wait(0.2)


SERVER_HISTOGRAMS = (
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "request_queue_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
    "e2e_request_latency_seconds",
    "request_prompt_tokens",
)
SERVER_COUNTERS = (
    "prompt_tokens_total",
    "prompt_tokens_cached_total",
    "generation_tokens_total",
    "num_preemptions_total",
    "spec_decode_num_drafts_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "spec_decode_num_verified_tokens_total",
    "spec_decode_num_accepted_tokens_per_pos_total",
    "spec_decode_num_verified_tokens_per_pos_total",
)
SERVER_SERIES = frozenset(SERVER_COUNTERS) | {
    f"{histogram}_{suffix}" for histogram in SERVER_HISTOGRAMS
    for suffix in ("bucket", "count", "sum")
}


def parse_server_metrics(raw):
    series = {}
    for name, labels, raw_value in re.findall(
        r"^vllm:([a-z_]+)(\{[^}]*\})?\s+(\S+)", raw, re.M,
    ):
        if name in SERVER_SERIES:
            value = float(raw_value)
            if not isfinite(value) or value < 0:
                raise ValueError(f"Invalid counter {name}{labels}: {value}")
            series[name + labels] = value
    if not any(key.startswith("request_queue_time_seconds_count") for key in series):
        raise ValueError("Server queue histogram missing")
    return series


def server_snapshot(endpoint):
    with urlopen(endpoint + "/metrics", timeout=5) as response:
        return parse_server_metrics(response.read().decode())


def server_metric_delta(before, after):
    if before.keys() - after.keys():
        raise ValueError("Server metric series disappeared during the wave")
    delta = {key: value - before.get(key, 0.0) for key, value in after.items()}
    if any(value < 0 for value in delta.values()):
        raise ValueError("Server metrics reset during the wave")
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18746")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--salt", required=True, help="Use a fresh salt for every measured wave")
    parser.add_argument("--request-timeout", type=float, default=180,
                        help="HTTP inactivity timeout in seconds for each completion")
    parser.add_argument("--expected-cached-tokens", type=int, default=0,
                        help="Require this exact prefix hit for every replayed prompt")
    prompt_options = parser.add_mutually_exclusive_group()
    prompt_options.add_argument("--save-prompts", type=Path, help="Save exact generated token IDs for replay")
    prompt_options.add_argument("--replay-prompts", type=Path, help="Reuse a token-ID bundle with a compatible tokenizer")
    parser.add_argument("--server-metrics", action="store_true", default=True,
                        help="Collect server histogram and counter deltas for the isolated wave")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.endpoint = args.endpoint.rstrip("/")
    if urlsplit(args.endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Use a loopback benchmark endpoint")
    if min(args.input_tokens, args.output_tokens, args.concurrency) < 1:
        parser.error("Token counts and concurrency must be positive")
    if not isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("Request timeout must be finite and positive")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", args.salt):
        parser.error("Use a cache salt of 1-128 letters, digits, periods, underscores or hyphens")
    if not 0 <= args.expected_cached_tokens < args.input_tokens:
        parser.error("Expected prefix length must be in [0, input length)")
    if args.expected_cached_tokens and not args.replay_prompts:
        parser.error("Prefix measurements require a verified replay bundle")
    if args.output.exists():
        parser.error("Provide a new output path")

    if args.save_prompts is not None and args.save_prompts.resolve() == args.output.resolve():
        parser.error("Use distinct result and prompt-bundle paths")
    try:
        prompts = prompt_batch(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    server_before = {}
    server_delta = None
    server_error = None
    if args.server_metrics:
        try:
            server_before = server_snapshot(args.endpoint)
        except (OSError, ValueError) as error:
            server_error = str(error)
    # The barrier action runs once before any waiting thread can return.
    epoch = []
    barrier = Barrier(args.concurrency + 1, action=lambda: epoch.append(time.monotonic()))
    samples, errors = [], []
    stop = Event()
    sampler = Thread(target=sample_scheduler, args=(args.endpoint, stop, samples, errors))
    sampler.start()
    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as workers:
            jobs = [workers.submit(measure, args, i, ids, barrier, epoch) for i, ids in enumerate(prompts)]
            barrier.wait(timeout=20)
            requests = [job.result() for job in jobs]
            elapsed = time.monotonic() - epoch[0]
    finally:
        stop.set()
        sampler.join()
    if args.server_metrics and server_error is None:
        try:
            server_delta = server_metric_delta(server_before, server_snapshot(args.endpoint))
        except (OSError, ValueError) as error:
            server_error = str(error)
    server_evidence = ({"server_metric_deltas": server_delta, "server_metric_error": server_error}
                       if args.server_metrics else {})
    completed = [row for row in requests if "error" not in row]
    ttfts = sorted(row["ttft_s"] for row in completed)
    decode_rates = [row["decode_tps"] for row in completed if row["decode_tps"] is not None]
    with args.output.open("x") as stream:
        json.dump({
            "schema": 2, "model": args.model, "salt": args.salt, "input_tokens": args.input_tokens,
            "output_tokens": args.output_tokens, "submitted": args.concurrency,
            "completed": len(completed), "elapsed_s": elapsed,
            "expected_cached_tokens": args.expected_cached_tokens,
            "request_timeout_s": args.request_timeout,
            "prompt_source": "token-id bundle" if args.replay_prompts else "synthetic C# declarations",
            "aggregate_output_tps": sum(row["usage"]["completion_tokens"] for row in completed) / elapsed,
            "median_ttft_s": median(ttfts) if ttfts else None,
            "p95_ttft_s": ttfts[ceil(0.95 * len(ttfts)) - 1] if ttfts else None,
            "median_request_decode_tps": median(decode_rates) if decode_rates else None,
            "seconds_by_open_stream_count": stream_overlap(requests),
            "peak_active": max((row["running"] for row in samples), default=None),
            "peak_queued": max((row["waiting"] for row in samples), default=None),
            "peak_kv_fraction": max((s["kv_fraction"] for s in samples
                                     if s["kv_fraction"] is not None), default=None),
            "scheduler_samples": len(samples), "sampling_errors": errors, "requests": requests,
            **server_evidence,
        }, stream, indent=2)
        stream.write("\n")
    return int(len(completed) != args.concurrency or not samples or bool(errors) or server_error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
