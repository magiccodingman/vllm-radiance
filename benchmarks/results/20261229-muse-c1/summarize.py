"""Compact, privacy-preserving summaries of serial BetterBench C1 captures."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def report(root):
    runs = json.loads((root / "results.json").read_text())
    rows = [json.loads(p.read_text())["record"]
            for p in sorted((root / "receipts").glob("request-*.json"))]
    counts = list(map(json.loads, (root / "counters").read_text().splitlines()))
    assert len(rows) == len(counts) == 96 and all(r["ok"] for r in rows)
    assert runs["config"]["warmup"] == 2 and runs["config"]["greedy"]
    scored = [(r, c) for i, (r, c) in enumerate(zip(rows, counts)) if i % 12 >= 2]
    groups = runs["single_stream"]
    assert len(groups) == 8 and all(len(v) == 10 for v in groups.values())
    medians = {k: median(x["decode_tps"] for x in v) for k, v in groups.items()}
    tokens = sum(r["completion_tokens"] for r, c in scored)
    drafted = sum(c[0] for r, c in scored)
    accepted = sum(c[1] for r, c in scored)
    assert all(c[0] > 0 and c[0] % 15 == 0 for _, c in scored)
    steps = drafted // 15
    ms = sum(r["elapsed_ns"] / 1e6 - r["ttft_ms"] for r, c in scored)
    return dict(
        input_sha256=digest([r["messages_sha256"] for r in rows]),
        config_sha256=digest(runs["config"]),
        outputs=[digest(r["text_sha256"]) for r in rows],
        weighted_tps=round(sum(v * runs["config"]["weights"][k] for k, v in medians.items()), 3),
        category_medians={k: round(v, 3) for k, v in medians.items()},
        completions=tokens, proposed=drafted, accepted=accepted,
        tokens_per_proposal_block=round(tokens / steps, 4),
        decode_ms_per_proposal_block=round(ms / steps, 4),
        decode_seconds=round(ms / 1000, 3),
    )


if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:]:
        record = report(Path(name))
        outputs = record.pop("outputs")
        if not out:
            reference = outputs
        record["changed_vs_first_including_warmups"] = sum(a != b for a, b in zip(reference, outputs))
        record["output_sha256"] = digest(outputs)
        out[Path(name).name] = record
    for key in ("input_sha256", "config_sha256"):
        assert len({r[key] for r in out.values()}) == 1
    print(json.dumps(out, indent=2))
