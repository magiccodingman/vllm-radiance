"""Paired, nested-token agent histories and RULER-style diagnostics, not official RULER."""

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

tok = Tokenizer.from_file(
    os.environ["RAD_TOKENIZER_ROOT"]
    + "/Muse-Glimmer-1.5-30B-INT4-a40eef96/tokenizer.json"
)


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def suite(seed, limit):
    rng = random.Random(61170 + seed)

    def code():
        return str(rng.randrange(100001, 999999))

    ids = enc(
        "<|start|>user<|message|>Use only this chronological project log to answer the question at the end. Ignore unrelated work. Later approved decisions supersede older decisions.\n"
    )

    def fill(n):
        while len(ids) < n:
            lines = []
            for _ in range(96):
                team = rng.choice(
                    [
                        "Ibis",
                        "Rose",
                        "Reed",
                        "Birch",
                        "Reef",
                        "Spruce",
                        "Aster",
                        "Amber",
                        "Fern",
                    ]
                )
                action = rng.choice(
                    [
                        "tested build",
                        "rejected plan",
                        "copied artifact",
                        "proposed patch",
                        "archived report",
                        "reverted tag",
                        "rescanned index",
                    ]
                )
                lines.append(
                    f"{team}-{rng.randrange(10, 999)} {action} {code()} on node {rng.randrange(5, 99)}. Reference {code()}.\n"
                )
            ids.extend(enc("".join(lines))[: n - len(ids)])

    sticky = code()
    ids.extend(
        enc(
            f"Permanent store: key Aurora has value {sticky}. This key is never updated.\n"
        )
    )
    for k in (32, 64, 128, 256, 512, 1024):
        if k > limit:
            break
        n = k * 1024 - 2048
        a, b, c, old, new, hold, route, version, other, ref = [
            code() for _ in range(10)
        ]
        label = f"Orchid-{k}"
        v = f"elm_{k}"
        ids.extend(
            enc(f"""Begin {label}. For this project only:
The magic number for {label} north is {a}.
Set {v} = {ref}. The dev build is {other}.
The release lead approved build {old} for staging. Production needs a separate signoff.
The emergency fallback route is {route}.\n""")
        )
        fill(n * 7 // 10)
        ids.extend(
            enc(f"""For {label} the magic number for east is {b}. Set maple_{k} = {v}.
The lead replaced the previous staging approval with build {new}.
The package client_{k} imports lib_{version}. Its optional debug package imports lib_{other}.
Job {hold} is blocked. Production deployment approval remains pending.\n""")
        )
        fill(n * 9 // 10)
        ids.extend(
            enc(f"""For {label} the magic number for west is {c}. Set oak_{k} = maple_{k}.
A developer suggested restoring build {old} for staging. No approval followed this suggestion.
Rerouting is only a suggestion. No production signoff was issued.\n""")
        )
        fill(n)
        queries = [
            ("early", "What is the permanent value of key Aurora?", sticky),
            (
                "keys",
                f"Give the three magic numbers for {label} in north, east, west order.",
                f"{a} {b} {c}",
            ),
            (
                "trace",
                f"What is the numeric value of oak_{k} after tracing all assignments?",
                ref,
            ),
            (
                "update",
                f"Which staging build number is currently approved for {label}?",
                new,
            ),
            (
                "tools",
                f"For {label} return the blocked job number and its emergency fallback route, in that order.",
                f"{hold} {route}",
            ),
            (
                "code",
                f"What is the library number imported directly by client_{k}, excluding debug dependencies?",
                version,
            ),
            (
                "orchestrate",
                f"For {label} supply the approved staging build followed by the blocked job number and YES or NO for whether production rollout is authorized.",
                f"{new} {hold} NO",
            ),
            (
                "absent",
                f"What is the production signoff ticket number for {label}? If no ticket is given return UNKNOWN.",
                "UNKNOWN",
            ),
        ]
        yield k, ids.copy(), queries


def run(args):
    path = Path("data/" + args.tag + "-ladder.jsonl")
    with httpx.Client(
        timeout=2400,
        trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
    ) as cl:
        for k, ids, queries in suite(args.seed, args.limit):
            if k < args.start:
                continue
            for kind, q, gold in queries:
                p = ids + enc(
                    "\nEnd of log. "
                    + q
                    + " Reply with the requested values only, separated by spaces. No commentary.<|eot|><|start|>assistant to=user<|message|>"
                )
                t = time.monotonic()
                r = cl.post(
                    "http://127.0.0.1:19883/v1/completions",
                    json={
                        "model": "muse15",
                        "prompt": p,
                        "max_tokens": 40,
                        "temperature": 0,
                    },
                )
                if not r.is_success:
                    raise RuntimeError(r.status_code, r.text[:240])
                j = r.json()
                txt = j["choices"][0]["text"].strip()
                norm = " ".join(re.findall(r"\d+|YES|NO|UNKNOWN", txt.upper()))
                d = {
                    "seed": args.seed,
                    "length": k,
                    "task": kind,
                    "answer": txt,
                    "gold": gold,
                    "exact": txt == gold,
                    "values": norm == gold,
                    "wall": time.monotonic() - t,
                    "promptHash": hashlib.sha256(json.dumps(p).encode()).hexdigest(),
                    "timings": j["timings"],
                }
                assert j["usage"]["prompt_tokens"] == len(p)
                with path.open("a") as f:
                    print(json.dumps(d), file=f)
                print(
                    k,
                    kind,
                    norm == gold,
                    txt[:50],
                    round(d["wall"], 2),
                    j["timings"]["cache_n"],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("seed", type=int)
    parser.add_argument("limit", type=int)
    parser.add_argument("--start", type=int, default=32)
    run(parser.parse_args())
