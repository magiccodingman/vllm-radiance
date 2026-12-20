"""Summarize private one-task replays without disclosing reasoning."""
import hashlib
import json
from pathlib import Path
import sys

def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


reference = json.loads(Path(sys.argv[1]).read_bytes())
if digest(reference) != "aee49c679ffcd866d8b49208eb438567a98e16aea4483e119ccd0a4ae2a64365":
    raise ValueError("Unexpected R82 IDs")
out = {}
tokens = {}
for path in sys.argv[2:]:
    name = Path(path).parent.name
    reply = json.loads(Path(path).read_bytes())
    choice, = reply["choices"]
    ids = choice["token_ids"]
    if (name in tokens or name not in ("direct", "draft") or not ids
            or reply["usage"]["prompt_tokens"] != 181
            or reply["usage"]["completion_tokens"] != len(ids)
            or not all(type(i) is int and i >= 0 for i in ids)):
        raise ValueError("Invalid comparison input")
    tokens[name] = ids
    out[name] = dict(seconds=reply["elapsed"], finish=choice["finish_reason"], tokens=len(ids),
                     ids_sha256=digest(ids), first_difference_r82=first_difference(ids, reference),
                     stripped_text_sha256=hashlib.sha256(choice["text"].strip().encode()).hexdigest(),
                     opens=ids.count(248068), closes=ids.count(248069))
if set(tokens) == {"direct", "draft"}:
    out["first_difference_paired"] = first_difference(tokens["direct"], tokens["draft"])
print(json.dumps(out, indent=2))
