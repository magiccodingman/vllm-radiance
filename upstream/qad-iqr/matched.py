"""Paired standalone wall-time and greedy ID controls, after !117 probe.py."""

from pathlib import Path
import sys
import json
import time

sys.path.insert(0, "source")
import serve_screen as s  # noqa: E402

s.address = "http://127.0.0.1:" + sys.argv[1]
d = Path(sys.argv[2])
p = json.loads(Path("benchmarks/prefix.json").read_text())
assert len(p) == 206
for i in range(150):
    try:
        with s.request("/health"):
            break
    except OSError:
        time.sleep(0.5)
else:
    raise RuntimeError("startup failed")


def wave(size, context, count, reverse=False):
    prompts = [(p * ((context + 205) // 206))[:context] for _ in range(size)]
    for i in range(1, size):
        prompts[i][150] = 300 + i
    if reverse:
        prompts.reverse()
    before = s.stats()
    t = time.monotonic()
    with s.request(
        "/v1/completions",
        dict(
            model="muse",
            prompt=prompts,
            temperature=0,
            max_tokens=count,
            ignore_eos=True,
            return_token_ids=True,
        ),
    ) as res:
        obj = json.load(res)
    seconds = time.monotonic() - t
    after = s.stats()
    delta = {k: v - before[k] for k, v in after.items()}
    rows = sorted(obj["choices"], key=lambda e: e["index"])
    assert [r["index"] for r in rows] == list(range(size))
    assert obj["usage"]["completion_tokens"] == count * size
    ids = [r["token_ids"] for r in rows]
    assert all(len(row) == count for row in ids)
    if reverse:
        ids.reverse()
    out = dict(
        size=size,
        context=context,
        count=count,
        reverse=reverse,
        counters=delta,
        elapsed=seconds,
        tps=size * count / seconds,
        ids=ids,
    )
    print(size, context, count, reverse, round(out["tps"], 3), delta, flush=True)
    return out


schedule = [
    (1, 206, 1),
    (1, 171, 64),
    (1, 171, 128),
    (4, 171, 128),
    (8, 171, 128),
    (16, 171, 128),
    (4, 2048, 64),
    (4, 171, 128, True),
    (1, 171, 128),
]
with (d / "waves.jsonl").open("x") as f:
    for spec in schedule:
        f.write(json.dumps(wave(*spec)) + "\n")
        f.flush()
