"""Compare private R165 and R166 token traces. Never emit application text."""
from pathlib import Path
import hashlib
import json
import sys


def digest(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def compare(a, b):
    n = min(len(a["token_ids"]), len(b["token_ids"]))
    i = diff(a["token_ids"], b["token_ids"])
    result = {"compared": n, "first_id_delta": i}
    if not a.get("logprobs") or not b.get("logprobs"):
        return result
    end = n if i is None else i + 1
    x, y = [v["logprobs"]["top_logprobs"][:end] for v in (a, b)]
    if len(x) != end or len(y) != end:
        raise ValueError("Incomplete scores")
    result.update(same_history_positions=end, first_top_delta=diff(x, y),
                  changed_top=sum(p != q for p, q in zip(x, y)),
                  changed_keys=sum(p.keys() != q.keys() for p, q in zip(x, y)))
    if i is not None:
        result.update(top_at_split_equal=x[i] == y[i],
                      top_at_split=[sorted(scores[i].values(), reverse=True) for scores in (x, y)],
                      chosen_at_split=[v["logprobs"]["token_logprobs"][i] for v in (a, b)])
    return result


old = Path(sys.argv[1])
out = {"traces": {}, "comparisons": {}, "raw": {}}
samples = {}
for mode in ("direct", "draft"):
    here = Path(mode)
    if not (here / "scores-1.json").exists():
        continue
    for label, path, length in (("prior", old / mode / "app14.json", 8192),
                                ("full", here / "app14.json", 8192),
                                ("a", here / "scores-0.json", 3072),
                                ("b", here / "scores-1.json", 3072)):
        reply = read(path)
        row, = reply["choices"]
        ids = row["token_ids"]
        if len(ids) != length or reply["usage"]["prompt_tokens"] != 181 or row["finish_reason"] != "length":
            raise ValueError("Review changed completion length or finish")
        key = mode + "-" + label
        samples[key] = row
        out["traces"][key] = dict(length=length, ids_sha256=digest(ids), seconds=reply["elapsed"],
                                  closes=ids.count(248069))
    for a, b in (("prior", "full"), ("full", "a"), ("full", "b"), ("a", "b")):
        out["comparisons"][mode + "-" + a + "-" + b] = compare(samples[mode+"-"+a], samples[mode+"-"+b])
    if not (here / "raw-32512.json").exists():
        continue
    for line, previous in zip(open(here / "raw.jsonl"), open(old / mode / "raw.jsonl"), strict=True):
        now, prev = map(json.loads, (line, previous))
        n = now["length"]
        row, = read(here / f"raw-{n}.json")["choices"]
        if now["ids"] != row["token_ids"] or now["input_ids_sha256"] != prev["input_ids_sha256"]:
            raise ValueError("Retrieval input or output mismatch")
        scores = row["logprobs"]["top_logprobs"]
        out["raw"][mode + "-" + str(n)] = dict(same_ids=now["ids"] == prev["ids"],
            passed=now["passed"], first_scores=scores[:2], decoded_first=row["logprobs"]["tokens"][:2])
if "draft-a" in samples and "direct-a" in samples:
    for tag in ("full", "a", "b"):
        out["comparisons"]["paired-"+tag] = compare(samples["direct-"+tag], samples["draft-"+tag])
print(json.dumps(out, indent=2, allow_nan=False))
