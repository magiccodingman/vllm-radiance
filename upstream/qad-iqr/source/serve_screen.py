"""Offline, single-user native timing and greedy comparison. Run inside source/run gpu."""

from pathlib import Path
import json
import re
import hashlib
import urllib.request
import urllib.error
from time import perf_counter as clock

root = Path("/lab")
address = "http://127.0.0.1:17439"


def request(path, body=None):
    return urllib.request.urlopen(
        urllib.request.Request(
            address + path,
            None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        ),
        timeout=120,
    )


def counters(text):
    out = {}
    for row in text.splitlines():
        m = re.fullmatch(
            r"radiance:(draft_tokens|draft_accepted|prefill_tokens|decode_tokens|attn_cached_tokens)_total(?:\{.*\})?\s+([0-9.eE+-]+)",
            row.strip(),
        )
        if m:
            name = m[1]
            assert name not in out
            out[name] = int(float(m[2]))
    assert {"draft_tokens", "draft_accepted", "decode_tokens"} <= out.keys(), out
    return out


def stats():
    with request("/metrics") as res:
        return counters(res.read().decode())


def generate(prompt, n):
    before = stats()
    t = clock()
    parts = []
    times = []
    usage = None
    finish = None
    done = False
    with request(
        "/v1/completions",
        dict(
            model="muse",
            prompt=prompt,
            max_tokens=n,
            ignore_eos=True,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        ),
    ) as res:
        for raw in res:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            item = json.loads(data)
            if item.get("usage"):
                usage = item["usage"]
            for c in item["choices"]:
                if c.get("text"):
                    times.append(clock() - t)
                    parts.append(c["text"])
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
    elapsed = clock() - t
    assert done and times and usage and usage["completion_tokens"] == n, (
        done,
        len(parts),
        usage,
        finish,
    )
    after = stats()
    delta = {k: v - before[k] for k, v in after.items()}
    assert (
        all(v >= 0 for v in delta.values())
        and delta["draft_tokens"] >= delta["draft_accepted"]
    )
    return dict(
        usage=usage,
        finish=finish,
        prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),
        output="".join(parts),
        counters=delta,
        acceptance=delta["draft_accepted"] / delta["draft_tokens"]
        if delta["draft_tokens"]
        else None,
        events=times,
        first_text_s=times[0],
        elapsed_s=elapsed,
        wall_tps=n / elapsed,
        after_first_text_tps=(n - 1) / (elapsed - times[0]),
    )
