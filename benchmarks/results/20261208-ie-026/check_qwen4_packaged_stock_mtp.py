"""Check unmarked stock TP2 native MTP and paired greedy/sampled repeatability."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from check_qwen4_packaged_natural import BASE, MODEL, TASKS, digest, request


COUNTERS = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "drafted": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
}


def counters():
    with urlopen(BASE + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    return {
        key: sum(float(line.rsplit(None, 1)[-1]) for line in lines
                 if line.startswith((name + "{", name + " ")))
        for key, name in COUNTERS.items()
    }


def run(root, frozen, *, full_decode=False):
    natural = json.loads(frozen.read_text())["cases"]
    before = counters()
    rows = []
    for task, (prompt, _) in TASKS.items():
        for temp in (0, 0.6):
            completed = []
            for _ in range(2):
                payload = dict(model=MODEL, prompt=prompt, temperature=temp, top_p=1, seed=125,
                               max_tokens=32, ignore_eos=True, logprobs=5, return_token_ids=True)
                with request("/v1/completions", payload) as response:
                    obj = json.load(response)
                choice, = obj["choices"]
                if len(choice["token_ids"]) != 32 or choice["finish_reason"] != "length":
                    raise ValueError("MTP control returned an incomplete wire")
                completed.append(choice)
            control = natural[task]["temperature_controls"][str(temp)]["arms"]["stock"]
            first = completed[0]
            rows.append(dict(task=task, temperature=temp,
                             repeat_wire_exact=all(first[k] == completed[1][k]
                                                   for k in ("token_ids", "text", "logprobs")),
                             target_only_tokens_exact=digest(first["token_ids"]) == control["output_sha256"],
                             target_only_scores_exact=digest(first["logprobs"]) == control["score_sha256"]))
    after = counters()
    delta = {key: after[key] - before[key] for key in COUNTERS}
    if not full_decode and (not delta["drafts"] > 0 or not delta["drafted"] >= delta["accepted"] > 0):
        raise ValueError("Native MTP did not return attributable proposal and acceptance counters")
    if full_decode and any(delta.values()):
        raise ValueError("The non-speculative FULL-decode control issued drafts")
    mode = "stock TP2 FULL_DECODE_ONLY" if full_decode else "stock eager TP2 MTP3"
    result = dict(image=(root / "target/image-id.txt").read_text().strip(), mode=mode,
                  counters=delta, cases=rows)
    if not full_decode:
        result["acceptance"] = delta["accepted"] / delta["drafted"]
    filename = "stock-full-decode.json" if full_decode else "stock-mtp.json"
    with (root / filename).open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--full-decode", action="store_true")
    args = parser.parse_args()
    run(args.root, args.frozen, full_decode=args.full_decode)
