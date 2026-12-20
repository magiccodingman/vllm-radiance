"""Inspect bounded target-only QSA records. Emit fingerprints, never hidden values."""
import json
from hashlib import sha256
from pathlib import Path
import sys

root = Path(sys.argv[1])
modes = ["full", "a", "b", "c", "d"][:int(sys.argv[2])]
if len(modes) not in (3, 5):
    raise ValueError("Unexpected trials")
summaries = {}
for i, mode in enumerate(modes):
    path = root / "direct" / ("app14.json" if i == 0 else f"scores-{i-1}.json")
    x = json.loads(path.read_bytes())
    ids = x["choices"][0]["token_ids"]
    if x["usage"]["prompt_tokens"] != 181 or len(ids) != (8192 if not i else 3072):
        raise ValueError("Wrong sample")
    summaries[mode] = sha256(json.dumps(ids[:3072]).encode()).hexdigest()

groups = {}
for pos in range(2918, 2924):
    rows = []
    for m in modes:
        for rank in (0, 1):
            item = json.loads((root / f"trace/{m}-{rank}-{pos}.json").read_bytes())
            if (item["pos"] != pos or item["rank"] != rank
                    or set(map(int, item["sites"])) != set(range(3, 40, 4))):
                raise ValueError("Incomplete site capture")
            rows.append(item)
    groups[pos] = dict(logit_hashes=len({r["logits"] for r in rows}),
                       hidden_hashes=len({r["hidden"] for r in rows}),
                       score_vectors=len({tuple(v["scores"] for v in r["sites"].values()) for r in rows}),
                       memberships=len({tuple(v["ids"] for v in r["sites"].values()) for r in rows}),
                       cutoff_ties=sorted({k for r in rows for k, v in r["sites"].items() if len(v["ties"])>1}),
                       rank_receipts=[r["sites"]["15"] for r in rows[:2]] if pos == 2921 else [])
print(json.dumps(dict(prefixes=summaries, positions=groups), indent=2))
