"""Check packaged TP2 projections in both scheduler-owned row slots."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import argparse
from check_qwen4_packaged_natural import MODEL, request
from qwen_r9700_lab.natural_telemetry import exact_native_id

PROMPTS = (
    "In C#, explain why a transaction should commit its checkpoint with its writes.",
    "Write a short C# example demonstrating the difference between a Task and a thread.",
)

def require(condition, message):
    if not condition:
        raise ValueError(message)


def post(path, payload):
    with request(path, payload) as reply:
        return json.load(reply)


def tokenize(prompt):
    ids = post("/tokenize", dict(model=MODEL, prompt=prompt, add_special_tokens=False))["tokens"]
    require(0 < len(ids) <= 512, "prompt outside the certified prefill bound")
    return ids

def complete(ids, owner):
    reply = post("/v1/completions", dict(model=MODEL, prompt=ids, request_id=owner,
                 seed=91, temperature=0, max_tokens=1, ignore_eos=True,
                 logprobs=5, return_token_ids=True))
    row, = reply["choices"]
    require(row["finish_reason"] == "length" and len(row["token_ids"]) == 1,
            "expected a single generated token")
    return {key: row[key] for key in ("token_ids", "text", "logprobs", "finish_reason")}

def trial(root, mode, sequence, focal_first, focal, peer):
    owner = f"ie026-mhm-{mode}-{sequence}"
    entries = [(focal, owner), (peer, f"grouped-peer-{sequence}")]
    if not focal_first:
        entries.reverse()
    plan = root / "admission" / "ie024-paired-admission.json"
    temp = plan.with_suffix(".tmp")
    temp.write_text(json.dumps([entry[1] for entry in entries]) + "\n")
    temp.replace(plan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(complete, *entry) for entry in entries]
        outputs = [future.result() for future in futures]
    receipts = []
    for rank in range(2):
        logfile = root / "capture" / f"rank{rank}.jsonl"
        records = map(json.loads, logfile.read_text().splitlines())
        rank_items = [item for item in records if exact_native_id(item["request"], owner)]
        require(len(rank_items) == 2 and
                {item["site"] for item in rank_items} == {"main_qkv", "gdn_qkvz"},
                f"{owner}: rank {rank} must emit one receipt for each projection")
        expected = dict(rank=rank, graph_mode="NONE", mode=mode,
                        rows=len(focal) + len(peer), focal_rows=len(focal),
                        focal_start=0 if focal_first else len(peer))
        for item in rank_items:
            require(all(item.get(key) == value for key, value in expected.items()) and
                    item.get("exact_crosscheck", False) == (mode == "check"),
                    f"{owner}: mismatched projection receipt {item}")
        receipts.extend(rank_items)
    return dict(mode=mode, focal_first=focal_first,
                focal=outputs[0 if focal_first else 1], peer=outputs[1 if focal_first else 0],
                receipts=receipts)

def main(root, heldout_rows):
    if heldout_rows:
        prompts = (
            "A C# background worker polls an outbox. Describe how cancellation, retry "
            "and an idempotency key interact when the database commits but the network drops.",
            "A C# cache holds mutable snapshots. Compare copy-on-write with a reader-writer "
            "lock when reads dominate and a writer sometimes fails validation.",
        )
        streams = [tokenize(prompt) for prompt in prompts]
        extent = heldout_rows
        # Repeat two different synthetic token histories to hold scheduler shape fixed.
        focal, peer = [(ids * ((extent + len(ids) - 1) // len(ids)))[:extent]
                       for ids in streams]
    else:
        focal, peer = map(tokenize, PROMPTS)
        extent = min(len(focal), len(peer))
        focal, peer = focal[:extent], peer[:extent]
    require(focal != peer, "expected distinct focal and peer histories")
    plan = root / "admission" / "ie024-paired-admission.json"
    require(not plan.exists(), "use a fresh admission directory")
    solo = {mode: complete(focal, f"ie026-mhm-{mode}-100")
            for mode in ("stock", "check", "cert")}
    require(solo["check"] == solo["cert"], "solo exact-check and certified wire disagree")
    (root / "solo-serving.json").write_text(json.dumps(solo, indent=2) + "\n")
    rows = []
    for focal_first in (True, False):
        for mode in ("stock", "check", "cert"):
            rows.append(trial(root, mode, len(rows) + 1, focal_first, focal, peer))
            path = root / "grouped-serving.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(rows, indent=2) + "\n")
            temp.replace(path)
        stock, check, cert = rows[-3:]
        require(check["focal"] == cert["focal"], "exact-check and certified wire disagree")
        require(stock["peer"] == check["peer"] == cert["peer"], "unmarked peer wire changed")
    comparisons = [
        dict(mode=row["mode"], focal_first=row["focal_first"],
             wire_exact=row["focal"] == solo[row["mode"]],
             token_exact=row["focal"]["token_ids"] == solo[row["mode"]]["token_ids"])
        for row in rows
    ]
    (root / "solo-grouped-comparison.json").write_text(json.dumps(comparisons, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="isolated run directory with admission and capture subdirectories")
    parser.add_argument("--heldout-rows", type=int, choices=range(1, 513), metavar="1..512",
                        help="use distinct held-out synthetic histories at this exact row count")
    args = parser.parse_args()
    main(args.root, args.heldout_rows)
