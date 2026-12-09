"""Require exact frozen token and logprob wire under one marked trace."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from qwen38_mtp_wire_capture import BASE, FIXTURES, digest, metric_counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("control","mtp"))
    p.add_argument("output", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    prompt = FIXTURES[0]
    data = dict(model="qwen38-ie026", prompt=prompt, temperature=0, seed=17,
                max_tokens=48, ignore_eos=True, return_token_ids=True,
                return_tokens_as_token_ids=True, logprobs=5, request_id="ie026-native-verifier")
    before = metric_counts()
    req = Request(BASE + "/v1/completions", data=json.dumps(data).encode(),
                  headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=180) as response:
        row, = json.load(response)["choices"]
    logs = row["logprobs"]
    expected = json.loads((args.archive/f"{args.mode}.private.json").read_text())[digest(prompt)]["initial"]
    actual = dict(ids=row["token_ids"],top=logs["top_logprobs"],chosen=logs["token_logprobs"])
    if actual!=expected or row["finish_reason"]!="length":
        raise ValueError("native verifier observation did not reproduce exact frozen wire")
    after = metric_counts()
    delta = {k: after[k]-v for k,v in before.items()}
    if args.mode=="mtp" and any(value <= 0 for value in delta.values()):
        raise ValueError("native verifier request did not exercise speculation")
    with args.output.open("x") as out:
        json.dump({"frozen_wire":True,"metric_delta":delta,"fixture_digest":digest(prompt)},out)


if __name__=="__main__":
    main()
