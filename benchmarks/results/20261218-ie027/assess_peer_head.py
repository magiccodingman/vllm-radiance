"""A02 same-history pre-sampler discriminator, no baseline replacement."""
import json
from pathlib import Path
import sys


def check_owner(row, rank):
    """The A02 witness has one committed row per step after rejection."""
    paired = row["mode"] == "second"
    owners = ["ordered-0", "ordered-1"] if paired else ["peer-0"]
    width = 1 if row["position"] == 10 else 4
    offsets = [0, 4, 4 + width] if paired else [0, width]
    if (row["rank"] != rank or row["owners"] != owners or row["offsets"] != offsets
            or row["rows"] != offsets[-1] or row["row"] != offsets[-2]
            or row["call"] != row["position"] - 10):
        raise ValueError("unexpected committed owner or verification geometry")


def assess(root, archived):
    out = {}
    modes = ("peeronly", "second")
    for mode in modes:
        reference = json.loads((archived / "parameter" / mode / "0.json").read_text())
        baseline = json.loads((root / "parameter/before" / (mode + ".json")).read_text())
        if baseline["peer"] != reference["peer"]:
            raise ValueError("historical peer drift")
        for role in reference:
            for field in ("prompt_token_ids", "token_ids", "text", "finish_reason"):
                if baseline[role][field] != reference[role][field]:
                    raise ValueError("historical output drift")
        for phase in ("before", "on", "after"):
            observed = json.loads((root / "parameter" / phase / (mode + ".json")).read_text())
            if observed != baseline:
                raise ValueError(f"wire drift in {phase} {mode}")
        out[mode] = reference["peer"]
    solo, paired = (out[m] for m in modes)
    prompt = solo["prompt_token_ids"]
    if (len(prompt) != 11 or paired["prompt_token_ids"] != prompt
            or solo["token_ids"][:3] != paired["token_ids"][:3]):
        raise ValueError("changed history")
    first = next(i for i, pair in enumerate(zip(*(out[m]["logprobs"]["top_logprobs"]
                                                  for m in modes))) if pair[0] != pair[1])
    if first != 2:
        raise ValueError("unexpected first unequal score")
    report = dict(run=root.name, control=archived.name, first_score=first,
                  wire_bracket_exact=True, ranks=[], rejected=[])
    for rank in range(2):
        entries = list(map(json.loads, (root / "trace" / f"rank{rank}.jsonl").read_text().splitlines()))
        rows = []
        for mode in modes:
            selected = [r for r in entries if r["mode"] == mode]
            # A rejected proposal can expose a position again. Do not
            # silently choose between multiple matching score rows.
            history = [prompt[-1], *solo["token_ids"][:2]]
            for row in selected:
                if not 10 <= row["position"] <= 12:
                    raise ValueError("out of scope")
                if row["consumed"] != history[row["position"] - 10]:
                    report["rejected"].append(row)
            selected = [r for r in selected if r["consumed"] == history[r["position"] - 10]]
            if ([r["position"] for r in selected] != [10, 11, 12]
                    or [r["consumed"] for r in selected] != [prompt[-1], *solo["token_ids"][:2]]
                    or any(r["rank"] != rank for r in selected)):
                raise ValueError("ambiguous history or incomplete capture")
            for row in selected:
                check_owner(row, rank)
            rows.append(selected)
        report["ranks"].append([dict(offset=i, head_equal=a["head"] == b["head"],
                                     logits_equal=a["logits"] == b["logits"],
                                     solo=a, paired=b) for i, (a, b) in enumerate(zip(*rows))])
    return report


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:])), indent=2))
