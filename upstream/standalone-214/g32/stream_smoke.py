"""Isolated Muse G32 TP2 checkpoint test. No credentials or generated text in reports."""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify(rows):
    require(
        [x["stage"] for x in rows] == ["cold", "warm", "restore", "reject"], "stages"
    )
    require(len({x["input"] for x in rows}) == 1, "different prompts")
    require(len({x["output"] for x in rows[:3]}) == 1, "G32 token mismatch")
    for row in rows:
        require(row["prompt"] == 16448 and row["tokens"] > 0, "length")
        hit = row["stage"] in ("warm", "restore")
        n = row["cached"]
        require((14336 <= n < 16448) if hit else n == 0, "unexpected cached tokens")
        require(n == row["cache_n"], "cache counters disagree")


def receipt(log, action):
    m = re.search(
        r"prefix cache: " + action + r" (\d+) entries \((\d+) tokens\), (\d+) snapshot",
        log,
    )
    require(m and int(m[2]) >= 14336 and int(m[3]) > 0, action + " receipt")
    return m.groups()


def check_log(log, stage):
    page = "52.81" if stage == "reject" else "32.50"
    for name, size in (("kv_full", page), ("kv_sliding", "158.44")):
        require(
            re.search(r"\b" + name + r" .*page\s+" + re.escape(size) + " KiB", log),
            name,
        )
    if stage == "reject":
        require(
            "written by another model, build or KV layout" in log, "layout accepted"
        )
        require("prefix cache: loaded" not in log, "unexpected load")
    if stage == "restore":
        receipt(log, "loaded")


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def capture(stage, root):
    import httpx
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(
        os.environ["RAD_TOKENIZER_ROOT"]
        + "/Muse-Glimmer-1.5-30B-INT4-a40eef96/tokenizer.json"
    )
    enc = lambda text: tok.encode(text, add_special_tokens=False).ids
    end = enc(
        "\nRepeat the marker 479221 exactly.<|eot|><|start|>assistant to=user<|message|>"
    )
    ids = (
        enc(
            "<|start|>user<|message|>"
            + "".join(
                f"Project {i} recorded its last sample at station {17 * i}.\n"
                for i in range(2000)
            )
        )[: 16448 - len(end)]
        + end
    )
    require(len(ids) == 16448, "short synthetic prompt")
    if stage == "input":
        print(digest(ids))
        return
    log = root / (("cold" if stage == "warm" else stage) + ".log")
    with httpx.Client(
        timeout=180,
        trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]},
    ) as client:
        start = time.monotonic()
        response = client.post(
            "http://127.0.0.1:19884/v1/completions",
            json={
                "model": "muse15",
                "prompt": ids,
                "max_tokens": 16,
                "return_token_ids": True,
                "temperature": 0,
            },
        )
        elapsed = time.monotonic() - start
        response.raise_for_status()
        data = response.json()
    check_log(log.read_text(), stage)
    u = data["usage"]
    out = data["choices"][0]["token_ids"]
    require(len(out) == u["completion_tokens"], "incomplete generation")
    row = {
        "stage": stage,
        "input": digest(ids),
        "output": digest(out),
        "wall": elapsed,
        "prompt": u["prompt_tokens"],
        "tokens": len(out),
        "cache_n": data["timings"]["cache_n"],
        "cached": u["prompt_tokens_details"]["cached_tokens"],
    }
    print(json.dumps(row), flush=True)
    with (root / "rows.jsonl").open("a") as f:
        print(json.dumps(row), file=f)


def selftest():
    rows = [
        {
            "stage": s,
            "input": "a",
            "output": "b",
            "prompt": 16448,
            "tokens": 8,
            "cache_n": n,
            "cached": n,
        }
        for s, n in zip(("cold", "warm", "restore", "reject"), (0, 14336, 14336, 0))
    ]
    verify(rows)
    for index, field, value in (
        (2, "output", "x"),
        (2, "cached", 0),
        (3, "cached", 14336),
        (0, "input", "x"),
        (1, "tokens", 0),
    ):
        altered = rows.copy()
        altered[index] = dict(rows[index], **{field: value})
        try:
            verify(altered)
        except ValueError:
            continue
        raise AssertionError(field)
    print("CPU validator passed")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
    elif mode == "verify":
        root = Path(sys.argv[2])
        verify([json.loads(x) for x in (root / "rows.jsonl").read_text().splitlines()])
        require(
            receipt((root / "cold.log").read_text(), "saved")
            == receipt((root / "restore.log").read_text(), "loaded"),
            "checkpoint counts",
        )
        print("Matched G32 restore and rejected wrong layout")
    else:
        capture(mode, Path(sys.argv[2]))
