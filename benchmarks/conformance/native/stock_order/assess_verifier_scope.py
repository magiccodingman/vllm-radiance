"""Compare per-rank verifier scopes without exporting request identifiers."""
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import sys


def summarize(path):
    owners = {}
    frames = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        rows = []
        for owner, slot, position, start, end in record["rows"]:
            request = owners.setdefault(owner, len(owners))
            rows.append([request, slot, position - start, end - start])
        frame = dict(batch=record["batch"], selected=record["selected"], rows=rows)
        if "graph_mode" in record:
            frame["graph_mode"] = record["graph_mode"]
        frames.append(frame)
    return frames


def compare(left, right):
    encoded = ([json.dumps(row, sort_keys=True) for row in rank] for rank in (left, right))
    matcher = SequenceMatcher(None, *encoded, autojunk=False)
    differences = [dict(operation=op, rank0_begin=a, rank1_begin=c,
                        rank0=left[a:b][:3], rank1=right[c:d][:3])
                   for op, a, b, c, d in matcher.get_opcodes() if op != "equal"]
    return dict(
        frames=[len(left), len(right)],
        per_rank_selected=[
            dict(sorted(Counter(record["selected"] for record in rank).items()))
            for rank in (left, right)
        ],
        per_rank_graph_mode=[
            dict(sorted(Counter(record["graph_mode"] for record in rank
                                if "graph_mode" in record and record["selected"]).items()))
            for rank in (left, right)
        ],
        difference_segments=len(differences),
        first_differences=differences[:5],
        exact=not differences and bool(left),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps(compare(*(summarize(root / f"ie023-natural-rank{rank}.jsonl")
                               for rank in range(2))), indent=2))
