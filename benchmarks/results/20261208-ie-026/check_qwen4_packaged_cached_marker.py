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


def completion(prompt, salt, output_tokens, marker=None):
    payload = dict(prompt=prompt, cache_salt=salt, temperature=0, seed=17,
                   max_tokens=output_tokens, ignore_eos=True, return_token_ids=True, logprobs=5)
    if marker:
        payload["request_id"] = f"ie026-mhm-cert-{marker}"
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


def probe_certified_producer(root, sentence):
    block = 2176
    marker = 1401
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
                or any(row["rank"] != rank or row["mode"] != "cert"
                       or row["graph_mode"] != "NONE" or row["rows"] != len(prompt)
                       or row["focal_start"] != 0 or row["focal_rows"] != len(prompt)
                       for row in selected)):
            raise ValueError(f"Missing complete certified producer evidence on rank {rank}")
        receipts.extend(selected)

    resumed = completion(prompt, salt, OUTPUT_TOKENS)
    cold = completion(prompt, uuid4().hex, OUTPUT_TOKENS)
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
    args = parser.parse_args()
    if args.certified_producer:
        probe_certified_producer(args.root, PROMPTS[0])
    else:
        main(args.root)
