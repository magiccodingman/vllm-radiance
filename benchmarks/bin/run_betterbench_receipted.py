#!/usr/bin/env python3
"""Run the pinned BetterBench CLI and keep completed stage evidence on interruption."""

import hashlib
import json
import os
import sys
import tempfile
import time
from functools import wraps
from pathlib import Path
from collections import Counter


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

    def observe_requests(self, function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            self.next_request += 1
            request = self.next_request
            start = time.monotonic_ns()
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
    runner.stream_chat = journal.observe_requests(runner.stream_chat)
    try:
        cli.main(args)
    except (Exception, SystemExit) as exc:
        journal.write("run.failure", {"error_type": type(exc).__name__})
        raise
    journal.write("run.complete", {"elapsed_ns": time.monotonic_ns() - journal.started})


if __name__ == "__main__":
    main()
