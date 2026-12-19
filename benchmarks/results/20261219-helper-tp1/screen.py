import concurrent.futures as cf
import json
import random
import sys
import time
import urllib.request as u

url = "http://127.0.0.1:18085/v1/completions"


def one(i):
    r = random.Random(
        (360000 if "--warm" in sys.argv else 350000) + c * 100 + i + length
    )
    p = [r.randrange(1000, 30000) for _ in range(length - 128)]
    data = {
        "model": "qwen4-35b-a3b",
        "prompt": p,
        "max_tokens": 128,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t = time.monotonic()
    times = []
    usage = None
    timing = None
    with u.urlopen(
        u.Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"}),
        timeout=240,
    ) as f:
        for line in f:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            x = json.loads(line[6:])
            if x.get("usage"):
                usage = x["usage"]
            if x.get("timings"):
                timing = x["timings"]
            if x["choices"] and x["choices"][0].get("text"):
                times.append(time.monotonic() - t)
    assert (
        usage and usage["prompt_tokens"] == len(p) and usage["completion_tokens"] == 128
    ), usage
    return {
        "usage": usage,
        "timing": timing,
        "first": times[0],
        "last": times[-1],
        "chunks": len(times),
    }


for a in [s for s in sys.argv[1:] if s != "--warm"]:
    length, c = map(int, a.split("x"))
    t = time.monotonic()
    with cf.ThreadPoolExecutor(c) as e:
        rows = list(e.map(one, range(c)))
    print(
        json.dumps({"cell": a, "wall": time.monotonic() - t, "rows": rows}), flush=True
    )
