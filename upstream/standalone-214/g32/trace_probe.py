"""Replay the missed 1M assignment against the same resident prefix."""

import sys

from ladder import Path, enc, httpx, json, os, suite

tag = sys.argv[1]
k, ids, questions = list(suite(1, 1024))[-1]
task, q, gold = questions[2]
assert task == "trace"
qs = [
    q,
    "Follow the assignments oak_1024 to maple_1024 to elm_1024. What number is stored in elm_1024?",
    "For Orchid-1024, resolve the variable oak_1024. Return its assigned number, ignoring the compass keys.",
    "What value was assigned directly to elm_1024?",
    q,
]
with httpx.Client(
    timeout=1800,
    trust_env=False,
    headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
) as c:
    for i, text in enumerate(qs):
        p = ids + enc(
            "\nEnd of log. "
            + text
            + " Reply with the requested values only, separated by spaces. No commentary.<|eot|><|start|>assistant to=user<|message|>"
        )
        r = c.post(
            "http://127.0.0.1:19883/v1/completions",
            json={"model": "muse15", "prompt": p, "max_tokens": 40, "temperature": 0},
        )
        r.raise_for_status()
        j = r.json()
        result = {
            "i": i,
            "target": gold,
            "answer": j["choices"][0]["text"].strip(),
            "timings": j["timings"],
        }
        print(i, gold, result["answer"], j["timings"]["cache_n"], flush=True)
        with Path("data/" + tag + "-probe.jsonl").open("a") as fp:
            print(json.dumps(result), file=fp)
