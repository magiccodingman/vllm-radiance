"""Compare unmarked and marked single-row continuation after device prefix reuse."""
import argparse
import json
import re
from pathlib import Path
from uuid import uuid4

from check_gdn_prefix_resume_live import PROMPTS, tokenize_fixture
from check_qwen4_packaged_natural import MODEL, digest, request


PREFIX = 4352
OUTPUT_TOKENS = 16
WIRE = ("token_ids", "text", "finish_reason", "logprobs")


def post(path, body):
    with request(path, {"model": MODEL, **body}) as response:
        return json.load(response)


def completion(prompt, salt, output_tokens, marker=None, *, request_id=None):
    payload = dict(prompt=prompt, cache_salt=salt, temperature=0, seed=17,
                   max_tokens=output_tokens, ignore_eos=True, return_token_ids=True, logprobs=5)
    if marker:
        payload["request_id"] = f"ie026-mhm-cert-{marker}"
    elif request_id:
        payload["request_id"] = request_id
    result = post("/v1/completions", payload)
    choice, = result["choices"]
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if usage["prompt_tokens"] != len(prompt) or len(choice["token_ids"]) != output_tokens:
        raise ValueError("Unexpected cache probe request geometry")
    return dict(cached=cached, **{field: choice[field] for field in WIRE})


def probe(sentence, marker):
    prompt = tokenize_fixture(post, sentence, PREFIX + 2)
    cold = completion(prompt[:-1], uuid4().hex, OUTPUT_TOKENS)
    cached = {}
    for arm in ("stock", "marked"):
        salt = uuid4().hex
        primer = completion(prompt, salt, 1)
        if primer["cached"] != 0:
            raise ValueError("Cache probe primer was not isolated")
        cached[arm] = completion(prompt[:-1], salt, OUTPUT_TOKENS,
                                 marker if arm == "marked" else None)
    if cold["cached"] != 0 or any(row["cached"] != PREFIX for row in cached.values()):
        raise ValueError("Required single-row cached continuation was not observed")
    return dict(marker=marker, prompt_sha256=digest(prompt[:-1]), prompt_tokens=PREFIX + 1,
                arms={arm: dict(cached=row["cached"], wire_sha256=digest([row[k] for k in WIRE]))
                      for arm, row in {"cold": cold, **cached}.items()},
                marked_equals_stock={k: cached["marked"][k] == cached["stock"][k] for k in WIRE},
                resumed_equals_cold={k: cached["stock"][k] == cold[k] for k in WIRE})


def probe_certified_producer(root, sentence, *, matched_consumers=False, projection="both",
                             marked_reuse=False):
    block = 2176
    marker = {"both": 1401, "main_qkv": 1402, "gdn_qkvz": 1403}[projection]
    prompt = tokenize_fixture(post, sentence, block + 1)
    salt = uuid4().hex
    producer = completion(prompt, salt, OUTPUT_TOKENS, marker)
    if producer["cached"] != 0:
        raise ValueError("Certified cache producer was not a fresh prefill")

    receipts = []
    for rank in (0, 1):
        path = root / "capture" / f"rank{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        selected = [
            row for row in rows
            if re.fullmatch(rf"cmpl-ie026-mhm-cert-{marker}-0(?:-[0-9a-f]{{8}})?", row["request"])
        ]
        if (len(selected) != 2 or {row["site"] for row in selected} != {"main_qkv", "gdn_qkvz"}
                or any(row["rank"] != rank
                       or row["mode"] != ("cert" if projection in ("both", row["site"]) else "stock")
                       or row["graph_mode"] != "NONE" or row["rows"] != len(prompt)
                       or row["focal_start"] != 0 or row["focal_rows"] != len(prompt)
                       for row in selected)):
            raise ValueError(f"Missing complete certified producer evidence on rank {rank}")
        receipts.extend(selected)

    resumed = completion(prompt, salt, OUTPUT_TOKENS,
                         request_id="ie026-cache-cert-resume" if matched_consumers else None)
    stock_salt = uuid4().hex
    cold = completion(prompt, stock_salt, OUTPUT_TOKENS,
                      request_id="ie026-cache-stock-primer" if matched_consumers else None)
    if matched_consumers:
        if resumed["cached"] != block or cold["cached"] != 0:
            raise ValueError("Required certified cache hit and stock primer were not observed")
        compare_cached_producers(root, prompt, block, producer, resumed, cold, salt, stock_salt, receipts,
                                 marked_reuse=marked_reuse)
        return

    with (root / "certified-cache-producer.json").open("x") as out:
        arms = dict(producer=producer, resumed=resumed, cold_stock=cold)
        parity = {field: producer[field] == resumed[field] for field in WIRE}
        json.dump(dict(prompt_tokens=len(prompt), prompt_sha256=digest(prompt),
                       arms={name: dict(cached=row["cached"],
                                        wire_sha256=digest([row[field] for field in WIRE]))
                             for name, row in arms.items()},
                       resumed_equals_certified_producer=parity,
                       projection_receipts=receipts), out, indent=2)
        out.write("\n")
    if resumed["cached"] != block or cold["cached"] != 0:
        raise ValueError("Required certified cache hit and cold isolation were not observed")
    if not all(parity.values()):
        raise ValueError("Resumed request differs from the fresh certified producer")


def compare_cached_producers(root, prompt, block, producer, resumed, cold, salt, stock_salt, receipts,
                             *, marked_reuse=False):
    stock_resume = completion(prompt, stock_salt, OUTPUT_TOKENS, request_id="ie026-cache-stock-resume")
    certified_repeat = completion(prompt, salt, OUTPUT_TOKENS)
    stock_repeat = completion(prompt, stock_salt, OUTPUT_TOKENS)
    arms = dict(certified_cold=producer, certified_resume=resumed,
                certified_repeat=certified_repeat, stock_cold=cold,
                stock_resume=stock_resume, stock_repeat=stock_repeat)
    pairs = (
        ("certified_cold", "stock_cold"),
        ("certified_cold", "certified_resume"),
        ("stock_cold", "stock_resume"),
        ("certified_resume", "stock_resume"),
        ("certified_resume", "certified_repeat"),
        ("stock_resume", "stock_repeat"),
    )
    comparisons = {}
    for left, right in pairs:
        a, b = arms[left], arms[right]
        comparisons[f"{left}__{right}"] = {
            "exact": {field: a[field] == b[field] for field in WIRE},
            "first_logprob_difference": {
                field: next((i for i, (x, y) in enumerate(zip(values, b["logprobs"][field], strict=True))
                             if x != y), None)
                for field, values in a["logprobs"].items()
            },
        }
    with (root / "certified-cache-matched-consumers.json").open("x") as out:
        json.dump(dict(prompt_tokens=len(prompt), prompt_sha256=digest(prompt),
                       cached_tokens={name: row["cached"] for name, row in arms.items()},
                       wire_sha256={name: digest([row[field] for field in WIRE])
                                    for name, row in arms.items()},
                       comparisons=comparisons, projection_receipts=receipts), out, indent=2)
        out.write("\n")
    if any(row["cached"] != (0 if name.endswith("_cold") else block) for name, row in arms.items()):
        raise ValueError("Matched consumer cache geometry changed")
    if marked_reuse:
        check_marked_reuse(root, prompt, block, salt, stock_salt, arms)
        return
    if not all(all(comparison["exact"].values()) for comparison in comparisons.values()):
        raise ValueError("Matched cache producer comparison detected a strict wire difference")



def check_marked_reuse(root, prompt, block, salt, stock_salt, arms):
    paths = [root / "capture" / f"rank{rank}.jsonl" for rank in (0, 1)]
    before = [path.read_bytes() for path in paths]
    cases = {}
    for arm, key, marker in (("certified", salt, 1501), ("stock", stock_salt, 1502)):
        marked = completion(prompt, key, OUTPUT_TOKENS, marker)
        expected = arms[f"{arm}_resume"]
        repeat = arms[f"{arm}_repeat"]
        cases[arm] = {"cached_tokens": marked["cached"],
                      "wire_sha256": digest([marked[field] for field in WIRE]),
                      "equals_own_unmarked": {field: marked[field] == expected[field] == repeat[field]
                                              for field in WIRE}}
    bypass = before == [path.read_bytes() for path in paths]
    with (root / "marked-producer-reuse.json").open("x") as out:
        json.dump(dict(prompt_sha256=digest(prompt), arms=cases,
                       no_marked_projection_dispatch=bypass,
                       producer_consumer_wire_exact=all(
                           arms["certified_resume"][field] == arms["stock_resume"][field]
                           for field in WIRE
                       )), out, indent=2)
    if not bypass or any(
        row["cached_tokens"] != block or not all(row["equals_own_unmarked"].values())
        for row in cases.values()
    ):
        raise ValueError("Marked cache reuse changed its own unmarked arm or projection receipts")


def main(root):
    cases = [probe(sentence, i) for i, sentence in enumerate(PROMPTS, 1201)]
    with (root / "cached-marker.json").open("x") as out:
        json.dump(cases, out, indent=2)
        out.write("\n")
    if not all(all(case["marked_equals_stock"].values()) for case in cases):
        raise SystemExit("Marked cache continuation differed from its unmarked control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--certified-producer", action="store_true")
    parser.add_argument("--matched-consumers", action="store_true")
    parser.add_argument("--marked-reuse", action="store_true")
    parser.add_argument("--projection", choices=("both", "main_qkv", "gdn_qkvz"), default="both")
    args = parser.parse_args()
    if args.marked_reuse and not args.matched_consumers:
        parser.error("--marked-reuse requires --matched-consumers")
    if args.projection != "both" and not args.matched_consumers:
        parser.error("--projection requires --matched-consumers")
    if args.matched_consumers and not args.certified_producer:
        parser.error("--matched-consumers requires --certified-producer")
    if args.certified_producer:
        probe_certified_producer(args.root, PROMPTS[0], matched_consumers=args.matched_consumers,
                                 projection=args.projection, marked_reuse=args.marked_reuse)
    else:
        main(args.root)
