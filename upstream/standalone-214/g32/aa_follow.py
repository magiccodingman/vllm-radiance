"""Disjoint AA-LCR supplement plus a frozen follow-up to case 44. No raw scratch text in the evidence file."""

import csv
import re
import sys
import zipfile

from ladder import Path, hashlib, httpx, json, os, time

tag = sys.argv[1]
out = Path("data/" + tag + "-follow.jsonl")
seen = (
    {json.loads(s)["case"] for s in out.read_text().splitlines()}
    if out.exists()
    else set()
)
with open("aa.csv", newline="") as f:
    items = {int(r["question_id"]): r for r in csv.DictReader(f)}


def prompt(i, z, variant):
    r = items[i]
    p = "Use only the documents below. Answer the final question briefly.\n"
    for name in r["data_source_filenames"].split(";"):
        matches = [k for k in z.namelist() if k.endswith("/" + name)]
        assert matches and len({z.read(k) for k in matches}) == 1
        src = z.read(matches[0]).decode()
        if variant == "labels" and "Smartsheet Inc. NYSE:SMAR" in src:
            suffix = "A" if "December 1, 2022" in src[:180] else "B"
            src = src.replace("Unknown Analyst", "Unidentified speaker " + suffix)
        p += name + "\n" + src + "\n\n"
    p += r["question"]
    if variant == "list":
        return (
            p
            + "\nList every analyst you counted by name and give the total. Do not explain."
        )
    if variant == "named":
        p += " Count only people whose identities can be matched by name. Exclude anonymous entries."
    return p + "\nGive only the short answer."


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def record(i, variant):
    label = str(i) + "-" + variant
    if label in seen:
        return
    p = prompt(i, z, variant)
    t = time.monotonic()
    response = cl.post(
        "http://127.0.0.1:19883/v1/chat/completions",
        json={
            "model": "muse15",
            "messages": [{"role": "user", "content": p}],
            "temperature": 0,
            "reasoning_effort": "low",
            "max_tokens": 1536,
        },
    )
    response.raise_for_status()
    j = response.json()
    c = j["choices"][0]
    m = c["message"]
    a = m.get("content") or ""
    trace = m.get("reasoning_content") or m.get("reasoning") or ""
    meta = {
        "keys": list(m),
        "chars": len(trace),
        "hash": digest(trace),
        "anonymous_mentions": len(
            re.findall(r"unknown|unidentified|anonymous|unnamed", trace, re.IGNORECASE)
        ),
    }
    print(
        label,
        j["usage"]["prompt_tokens"],
        a[:140],
        meta["chars"],
        meta["anonymous_mentions"],
        flush=True,
    )
    with out.open("a") as f:
        print(
            json.dumps(
                {
                    "case": label,
                    "qid": i,
                    "variant": variant,
                    "answer": a,
                    "meta": meta,
                    "finish": c["finish_reason"],
                    "wall": time.monotonic() - t,
                    "timings": j["timings"],
                    "usage": j["usage"],
                    "promptHash": digest(p),
                }
            ),
            file=f,
        )


with (
    zipfile.ZipFile("aa.zip") as z,
    httpx.Client(
        timeout=900,
        trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
    ) as cl,
):
    for variant in ["cold", "warm", "list", "named", "labels", "repeat"]:
        record(44, variant)
    for i in [
        6,
        7,
        8,
        9,
        22,
        23,
        24,
        25,
        26,
        55,
        56,
        57,
        58,
        59,
        63,
        64,
        69,
        70,
        71,
        94,
        95,
        96,
        97,
    ]:
        record(i, "new")
