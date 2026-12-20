"""IE-027-A03. Bind the score decision to the verified natural prefix."""
import json
import sys
from hashlib import sha256
from itertools import groupby
from pathlib import Path


def select(rows, mode, rank, history, *, all_rows=False):
    owner = "peer-0" if mode == "peeronly" else "ordered-1"
    committed = []
    for expected_call, (call, group) in enumerate(groupby(rows, key=lambda r: r["call"])):
        block = list(group)
        first = block[0]
        offsets = first["offsets"]
        owners = first["owners"]
        if (owners.count(owner) != 1 or len(owners) != len(set(owners))
                or len(offsets) != len(owners) + 1 or offsets[0] != 0
                or offsets[-1] != first["rows"] or call != expected_call
                or any(not 1 <= b-a <= 4 for a, b in zip(offsets, offsets[1:]))):
            raise ValueError("invalid owner offsets")
        lo, hi = offsets[owners.index(owner):owners.index(owner)+2]
        start = len(committed)
        if start >= len(history) or len(block) != min(hi-lo, len(history)-start):
            raise ValueError("incomplete verification block")
        rejected = False
        for j, row in enumerate(block):
            if (row["rank"] != rank or row["mode"] != mode or row["owners"] != owners
                    or row["offsets"] != offsets or row["rows"] != offsets[-1]
                    or row["row"] != lo+j or row["position"] != 10+start+j):
                raise ValueError("wrong verification row")
            if row["consumed"] != history[start+j]:
                rejected = True
            if not rejected:
                committed.append(row)
        if len(committed) == start:
            raise ValueError("unmatched committed input")
    if len(committed) != len(history):
        raise ValueError("history not covered")
    return committed if all_rows else committed[-1]


def assess(root, archive):
    modes = ("peeronly", "second")
    responses = {}
    for mode in modes:
        base = json.loads((root / "parameter/before" / (mode+".json")).read_text())
        prior = json.loads((archive / "parameter" / mode / "0.json").read_text())
        for phase in ("on", "after"):
            if json.loads((root / "parameter" / phase / (mode+".json")).read_text()) != base:
                raise ValueError(f"probe drift {phase} {mode}")
        for role in prior:
            for key in ("prompt_token_ids", "token_ids", "finish_reason", "text"):
                if base[role][key] != prior[role][key]:
                    raise ValueError("historical response drift")
        if base["peer"] != prior["peer"]:
            raise ValueError("peer score drift")
        responses[mode] = base["peer"]
    a, b = responses.values()
    if (len(a["prompt_token_ids"]) != 11 or a["prompt_token_ids"] != b["prompt_token_ids"]
            or a["token_ids"][:16] != b["token_ids"][:16]
            or (a["token_ids"][16], b["token_ids"][16]) != (4752, 803)):
        raise ValueError("changed decision history")
    history = [a["prompt_token_ids"][-1], *a["token_ids"][:16]]
    report = dict(run=root.name, wire_exact=True, ranks=[])
    for rank in range(2):
        rows = list(map(json.loads, (root / f"trace/rank{rank}.jsonl").read_text().splitlines()))
        pair = {}
        features = []
        taps = []
        for mode in modes:
            r = select([x for x in rows if x["mode"] == mode], mode, rank, history)
            if "taps" in r:
                current = select([x for x in rows if x["mode"] == mode], mode, rank,
                                 history, all_rows=True)
                taps.append([x["taps"] for x in current])
            path = root / "trace" / f"{mode}-{rank}-{r['call']}-{r['row']}.bf16"
            data = path.read_bytes()
            if (len(data) != 4096 or sha256(data).hexdigest() != r["head"]["sha256"]
                    or r["head"]["dtype"] != "torch.bfloat16"):
                raise ValueError("invalid head capture")
            features.append(data)
            pair[mode] = r
        if taps:
            left, right = taps
            pair["unequal_taps_by_index"] = [
                [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                for a, b in zip(left, right, strict=True)]
            pair["head_index"] = len(left[0])-1
        pair["different_words"] = sum(features[0][i:i+2] != features[1][i:i+2]
                                      for i in range(0,4096,2))
        report["ranks"].append(pair)
    return report


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:])), indent=2))
