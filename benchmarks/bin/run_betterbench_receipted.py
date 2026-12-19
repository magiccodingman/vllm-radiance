#!/usr/bin/env python3
"""Run the pinned BetterBench CLI and keep completed stage evidence on interruption."""

import hashlib
import json
import os
import sys
import tempfile
import time
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from collections import Counter


# The pinned client dispatches stream_chat_sync through asyncio.to_thread,
# which copies the current task context. Keep parallel streams independent.
_channels = ContextVar("betterbench_channels", default=None)


def observe_delta(function):
    @wraps(function)
    def wrapped(delta):
        result = function(delta)
        channels = _channels.get()
        if channels is not None:
            for key in ("content", "reasoning", "reasoning_content"):
                value = delta.get(key)
                if isinstance(value, str) and value:
                    if key not in channels:
                        channels[key] = hashlib.sha256()
                    channels[key].update(value.encode("utf-8"))
        return result
    return wrapped


class Receipts:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700)
        self.started = time.monotonic_ns()
        self.next_request = 0

    def write(self, name, value):
        payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
        envelope = {"sha256": hashlib.sha256(payload).hexdigest(), "record": value}
        with tempfile.NamedTemporaryFile(dir=self.root) as temporary:
            temporary.write(json.dumps(envelope, sort_keys=True, allow_nan=False).encode() + b"\n")
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(temporary.name, self.root / f"{name}.json")
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def observe_requests(self, function, *, fingerprints=False):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            self.next_request += 1
            request = self.next_request
            start = time.monotonic_ns()
            extra = {}
            if fingerprints:
                channels = {}
                token = _channels.set(channels)
                try:
                    result = await function(*args, **kwargs)
                finally:
                    _channels.reset(token)
                if result.ok and not channels:
                    raise ValueError("missing BetterBench text evidence")
                messages = args[2] if len(args) > 2 else kwargs["messages"]
                extra = {
                    "messages_sha256": hashlib.sha256(
                        json.dumps(messages, sort_keys=True, allow_nan=False).encode()
                    ).hexdigest(),
                    "text_sha256": {k: v.hexdigest() for k, v in channels.items()},
                    "finish_reason": result.finish_reason,
                }
            else:
                result = await function(*args, **kwargs)
            self.write(f"request-{request:06d}", {
                "offset_ns": start - self.started,
                "elapsed_ns": time.monotonic_ns() - start,
                "category": kwargs.get("category"),
                "prompt_id": kwargs.get("prompt_id"),
                "ok": result.ok,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "ttft_ms": result.ttft_ms,
                "decode_tps": result.decode_tps,
                **extra,
            })
            return result
        return wrapped

    def observe(self, name, function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            start = time.monotonic_ns()
            self.write(f"{name}.start", {"offset_ns": start - self.started})
            try:
                result = await function(*args, **kwargs)
            except Exception as exc:
                self.write(f"{name}.failure", {
                    "elapsed_ns": time.monotonic_ns() - start, "error_type": type(exc).__name__,
                })
                raise
            elapsed = time.monotonic_ns() - start
            self.write(f"{name}.result", {"elapsed_ns": elapsed, "result": result})
            return result
        return wrapped


def summarize(root):
    records = {}
    for path in sorted(Path(root).glob("*.json")):
        envelope = json.loads(path.read_text())
        record = envelope["record"]
        digest = hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if digest != envelope["sha256"]:
            raise ValueError(f"receipt digest mismatch: {path.name}")
        records[path.stem] = record
    if "run.start" not in records:
        raise ValueError("missing start receipt")
    counts = Counter("ok" if record["ok"] else "failed"
                     for name, record in records.items() if name.startswith("request-"))
    phases = {}
    for phase in ("single_stream", "prefill_sweep", "concurrency_sweep"):
        for suffix in ("result", "failure", "start"):
            record = records.get(f"{phase}.{suffix}")
            if record is not None:
                phases[phase] = {"status": suffix, "elapsed_ns": record.get("elapsed_ns")}
                break
    run_status = "complete" if "run.complete" in records else (
        "failed" if "run.failure" in records else "incomplete"
    )
    return {"status": run_status, "requests": dict(counts), "stages": phases}


def main():
    receipt_dir, *args = sys.argv[1:]
    if args == ["summarize"]:
        print(json.dumps(summarize(receipt_dir), indent=2))
        return
    from betterbench import cli, runner
    if not args or args[0] != "run":
        raise SystemExit("expected RECEIPT_DIR run [BetterBench options]")
    journal = Receipts(receipt_dir)
    journal.write("run.start", {"schema": 1, "utc_ns": time.time_ns()})
    for name in ("single_stream", "prefill_sweep", "concurrency_sweep"):
        setattr(cli, name, journal.observe(name, getattr(cli, name)))
    fingerprints = os.getenv("RADIANCE_BETTERBENCH_TEXT_HASHES") == "1"
    if fingerprints:
        from betterbench import client
        client._delta_text = observe_delta(client._delta_text)
    runner.stream_chat = journal.observe_requests(runner.stream_chat, fingerprints=fingerprints)
    try:
        cli.main(args)
    except (Exception, SystemExit) as exc:
        journal.write("run.failure", {"error_type": type(exc).__name__})
        raise
    journal.write("run.complete", {"elapsed_ns": time.monotonic_ns() - journal.started})


if __name__ == "__main__":
    main()
