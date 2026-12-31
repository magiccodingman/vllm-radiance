"""Short-answer screen, AA-LCR revision 9a77ef56b717057ade24ceab4d273712a0b4f19e."""

import csv
import sys
import zipfile

from ladder import Path, hashlib, httpx, json, os, time

z = zipfile.ZipFile("aa.zip")
tag = sys.argv[1]
out = Path("data/" + tag + "-aa.jsonl")
seen = {json.loads(r)["qid"] for r in out.open()} if out.exists() else set()
with (
    httpx.Client(
        timeout=900,
        trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
    ) as cl,
    open("aa.csv", newline="") as stream,
):
    for r in csv.DictReader(stream):
        i = int(r["question_id"])
        if i in seen or i not in (
            44,
            45,
            48,
            51,
            52,
            53,
            54,
            76,
            77,
            79,
            82,
            83,
            84,
            85,
            86,
            87,
            88,
            89,
        ):
            continue
        p = "Use only the documents below. Answer the final question briefly.\n"
        for name in r["data_source_filenames"].split(";"):
            matches = [k for k in z.namelist() if k.endswith("/" + name)]
            assert matches and len({z.read(k) for k in matches}) == 1, matches
            p += name + "\n" + z.read(matches[0]).decode() + "\n\n"
        p += r["question"] + "\nGive only the short answer."
        t = time.monotonic()
        resp = cl.post(
            "http://127.0.0.1:19883/v1/chat/completions",
            json={
                "model": "muse15",
                "messages": [{"role": "user", "content": p}],
                "temperature": 0,
                "reasoning_effort": "low",
                "max_tokens": 1536,
            },
        )
        resp.raise_for_status()
        j = resp.json()
        c = j["choices"][0]
        a = c["message"]["content"] or ""
        print(i, j["usage"]["prompt_tokens"], a[:65], flush=True)
        with out.open("a") as f:
            print(
                json.dumps(
                    {
                        "qid": i,
                        "answer": a,
                        "finish": c["finish_reason"],
                        "wall": time.monotonic() - t,
                        "timings": j["timings"],
                        "promptHash": hashlib.sha256(p.encode()).hexdigest(),
                    }
                ),
                file=f,
            )
