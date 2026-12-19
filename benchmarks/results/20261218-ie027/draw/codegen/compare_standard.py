"""Compare archived IE-027 standard journals in qualification scratch."""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter

FIELDS = ("messages_sha256", "prompt_id", "prompt_tokens", "text_sha256",
          "completion_tokens", "finish_reason")


def load(lane):
    lane = Path(lane)
    root = lane / "receipts"
    assert (root / "run.complete.json").is_file()
    rows = []
    for path in sorted(root.glob("request-*.json")):
        assert path.name == f"request-{len(rows)+1:06}.json"
        envelope = json.loads(path.read_bytes())
        row = envelope["record"]
        assert row["ok"]
        assert hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest() == envelope["sha256"]
        rows.append(row)
    assert len(rows) == 207
    return rows


def fingerprint(rows):
    values = [[r.get(key) for key in FIELDS] for r in rows]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def summary(rows):
    result = {"fingerprint": fingerprint(rows)}
    for name, part in (("single_with_warmups", rows[:96]), ("prefill", rows[96:111]),
                       ("concurrency", rows[111:])):
        result[name] = dict(count=len(part),
                            finishes=dict(Counter(r["finish_reason"] for r in part)),
                            with_content=sum("content" in (r.get("text_sha256") or {}) for r in part))
    return result


def compare(reference, current):
    return {key: [i for i,(a,b) in enumerate(zip(reference,current,strict=True),1)
                  if a.get(key)!=b.get(key)] for key in FIELDS}


if __name__ == "__main__":
    lanes = {name:load(name) for name in sys.argv[1:]}
    first = next(iter(lanes.values()))
    print(json.dumps(dict(summaries={k:summary(v) for k,v in lanes.items()},
                          against_first={k:compare(first,v) for k,v in list(lanes.items())[1:]}),indent=2))
