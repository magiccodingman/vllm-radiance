"""Deterministic application probes, no generated code is executed by the inference process."""

import json
import time
import hashlib
import urllib.error
from serve_screen import request, stats

coding = [
    (
        "merge",
        "public static int[][] Merge(int[][] intervals)",
        "Return the union of closed integer intervals sorted by start, merging touching endpoints. Empty input allowed. Avoid changing the input.",
    ),
    (
        "version",
        "public static int Compare(string a,string b)",
        "Compare dot-separated unsigned decimal version segments numerically with unlimited digit length, leading zeros allowed. Missing trailing segments count as zero. Return -1, 0 or 1. No BigInteger.",
    ),
    (
        "limit",
        "public static long MaxSum(int[] a,int k)",
        "Largest sum of any nonempty contiguous subarray with length at most k. Require O(n) time, include negative-only arrays. a is nonempty and 1<=k<=a.Length.",
    ),
    (
        "csv",
        "public static string[] Parse(string line)",
        "Parse one valid CSV line. Handle quoted commas, doubled double quotes in quoted fields and empty fields including trailing ones. No multiline fields.",
    ),
    (
        "stable",
        "public static string[] Recent(string[] names,int k)",
        "Return up to k distinct nonempty names in most-recent-first order. Input is oldest first. Trim whitespace, use ordinal case-insensitive uniqueness, keep the spelling of the newest occurrence. k>=0.",
    ),
    (
        "path",
        "public static int Distance(string[] grid)",
        "Shortest number of orthogonal steps from S to E in a rectangular grid with walls # and open dots. Both markers occur once. Return -1 if unreachable.",
    ),
]


def tasklist():
    for key, signature, desc in coding:
        yield (
            key,
            dict(
                messages=[
                    dict(
                        role="user",
                        content=f"Write C# for .NET 10. Return only this complete method inside a csharp code fence, no enclosing class, no tests. System, Collections.Generic, Linq and Text are imported. Signature: {signature}. {desc}",
                    )
                ]
            ),
            1024,
        )
    yield (
        "reason",
        dict(
            messages=[
                dict(
                    role="user",
                    content="A 13 min build and a 7 min lint start together. After build, run 5 min unit tests and 9 min integration tests in parallel. After both tests and lint, run a 4 min package and then 3 min publish. Return only the minimum whole minutes as digits.",
                )
            ]
        ),
        400,
    )
    tool = dict(
        type="function",
        function=dict(
            name="lookup_run",
            description="Read one CI run",
            parameters=dict(
                type="object",
                properties=dict(project=dict(type="string"), run=dict(type="integer")),
                required=["project", "run"],
                additionalProperties=False,
            ),
        ),
    )
    yield (
        "lookup",
        dict(
            messages=[
                dict(
                    role="user",
                    content="Use lookup_run for project Quartz and run 314. Wait for the result.",
                )
            ],
            tools=[tool],
        ),
        512,
    )
    yield (
        "retry",
        dict(
            messages=[
                dict(
                    role="user",
                    content="Look up run 12 for Nova. If it is superseded, look up its replacement.",
                ),
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id="call_1",
                            type="function",
                            function=dict(
                                name="lookup_run",
                                arguments='{"project":"Nova","run":12}',
                            ),
                        )
                    ],
                ),
                dict(
                    role="tool",
                    tool_call_id="call_1",
                    content='{"state":"superseded","replacement":48}',
                ),
            ],
            tools=[tool],
        ),
        512,
    )
    yield (
        "json",
        dict(
            messages=[
                dict(
                    role="user",
                    content="Return only a JSON object with fields project (string), failures (integer), and passing (boolean). Project Delta, 13 tests, 11 passed, two failed. Passing means no failures.",
                )
            ]
        ),
        384,
    )
    entries = [f"R{i:04d} = {((i * 57841 + 33733) % 999983):06d}" for i in range(3100)]
    yield (
        "retrieve",
        dict(
            messages=[
                dict(
                    role="user",
                    content="Index follows. Read the values exactly as printed.\n"
                    + "\n".join(entries)
                    + "\nGive only values for R0021, R1403 and R3047 in that order separated by commas. No spaces.",
                )
            ]
        ),
        384,
    )


def run_panel(dest):
    for key, spec, n in tasklist():
        payload = dict(
            model="muse", temperature=0, max_tokens=n, reasoning_effort="low", **spec
        )
        rec = {"key": key, "payload": payload}
        before = stats()
        start = time.monotonic()
        try:
            with request("/v1/chat/completions", payload) as resp:
                rec["result"] = json.load(resp)
        except urllib.error.HTTPError as exc:
            rec["error"] = [exc.code, exc.read().decode()[:1024]]
        rec["seconds"] = time.monotonic() - start
        after = stats()
        rec["counters"] = {k: v - before[k] for k, v in after.items()}
        (dest / f"{key}.json").write_text(json.dumps(rec, indent=2))
        print(
            key,
            round(rec["seconds"], 2),
            rec.get("error", rec.get("result", {}).get("usage")),
            flush=True,
        )
        if key == "merge" and "error" in rec:
            raise RuntimeError(rec["error"])


def run_rendered(dest):
    from pathlib import Path

    blob = Path("benchmarks/behavior-panel.json").read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    for task in json.loads(blob):
        key = task["key"]
        payload = dict(
            model="muse",
            temperature=0,
            max_tokens=task["max_tokens"],
            prompt=task["ids"],
        )
        rec = dict(key=key, panel_sha=digest)
        before = stats()
        start = time.monotonic()
        try:
            with request("/v1/completions", payload) as resp:
                rec["result"] = json.load(resp)
        except urllib.error.HTTPError as exc:
            rec["error"] = [exc.code, exc.read().decode()[:1024]]
        rec["seconds"] = time.monotonic() - start
        after = stats()
        rec["counters"] = {k: v - before[k] for k, v in after.items()}
        (dest / f"{key}.json").write_text(json.dumps(rec, indent=2))
        print(
            key,
            round(rec["seconds"], 2),
            rec.get("error", rec.get("result", {}).get("usage")),
            flush=True,
        )
        if "error" in rec:
            raise RuntimeError(rec["error"])
        assert rec["result"]["usage"]["prompt_tokens"] == len(task["ids"])
