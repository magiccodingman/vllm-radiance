"""Score NVIDIA/RULER subset with substring recall and strict coverage."""

import sys

from ladder import Path, enc, hashlib, httpx, json, os, time

tag = sys.argv[1]
out = Path("data/" + tag + "-ruler.jsonl")
seen = {json.loads(r)["case"] for r in out.open()} if out.exists() else set()
with httpx.Client(
    timeout=1500,
    trust_env=False,
    headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
) as cl:
    for length in map(int, sys.argv[2:]):
        for task in ("niah", "variable_tracking"):
            for i, r in enumerate(
                map(json.loads, Path(f"rdata/{task}{length}/validation.jsonl").open())
            ):
                case = f"{task}-{length}-{i}"
                if case in seen:
                    continue
                p = enc(r["input"] + r["answer_prefix"])
                assert len(p) + 100 <= length * 1024
                t = time.monotonic()
                response = cl.post(
                    "http://127.0.0.1:19883/v1/completions",
                    json={
                        "model": "muse15",
                        "prompt": p,
                        "temperature": 0,
                        "max_tokens": 100,
                    },
                )
                response.raise_for_status()
                j = response.json()
                txt = j["choices"][0]["text"].strip()
                recall = sum(x.lower() in txt.lower() for x in r["outputs"]) / len(
                    r["outputs"]
                )
                record = {
                    "case": case,
                    "prompt": len(p),
                    "promptHash": hashlib.sha256(json.dumps(p).encode()).hexdigest(),
                    "gold": r["outputs"],
                    "answer": txt,
                    "recall": recall,
                    "timings": j["timings"],
                    "wall": time.monotonic() - t,
                }
                print(case, len(p), recall, round(record["wall"], 1), flush=True)
                with out.open("a") as f:
                    print(json.dumps(record), file=f)
