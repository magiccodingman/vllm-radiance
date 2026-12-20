"""Classify layer-2 GDN stage mismatches after checking observer fidelity."""

import json
from pathlib import Path
import sys


PACKED = (2718, 2725)
STAGES = ("hip-input", "generic-input", "qkvz", "ba", "post-conv", "core", "gate-z", "normalized")


def capture(target, name, rank):
    path = target / "captures" / f"{name}-rank{rank}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if tuple(row["packed"] for row in rows) != PACKED or any(row["rank"] != rank for row in rows):
        raise ValueError(f"unexpected rank or placement in {name}")
    return rows


def compare(old, new, rank):
    baseline = capture(old, "early-producers", rank)
    observed = capture(new, "early-producers", rank)
    old_spans = capture(old, "producer-spans", rank)
    new_spans = capture(new, "producer-spans", rank)
    for previous, current, prev_span, curr_span in zip(baseline, observed, old_spans, new_spans, strict=True):
        for key in ("offsets", "ple_offsets"):
            if previous[key] != current[key]:
                raise ValueError(f"sample geometry changed: rank {rank}/{key}")
        for section, left, right in (("stages", previous, current), ("spans", prev_span, curr_span)):
            changed = [key for key, value in left[section].items() if right[section].get(key) != value]
            if changed:
                raise ValueError(f"observer fidelity failed: rank {rank}, {section}, {changed}")
    left, right = (row["stages"] for row in observed)
    pairs = (row["spans"]["2:gdn-input"] for row in new_spans)
    span_left, span_right = pairs
    if len(span_left) != 1424 or len(span_right) != 1424:
        raise ValueError("incomplete layer-2 GDN input span")
    full_input = [i for i, (a, b) in enumerate(zip(span_left, span_right, strict=True)) if a != b]
    offsets = observed[0]["offsets"]
    differing = {}
    for name in (*STAGES, "attention-output"):
        key = f"2:gdn-{name}" if name != "attention-output" else "2:attention-output"
        if key not in left and key not in right and name in ("hip-input", "generic-input"):
            continue
        if len(left[key]) != len(offsets) or len(right[key]) != len(offsets):
            raise ValueError(f"incomplete stage samples: rank {rank}/{key}")
        differing[name] = [i for i, a, b in zip(offsets, left[key], right[key], strict=True) if a != b]
    if bool("hip-input" in differing) == bool("generic-input" in differing):
        raise ValueError("expected one observed GDN input path")
    return {"full_input_differing_offsets": full_input, "sampled_differing_offsets": differing}


def wire(target):
    text = (target / "held-width3.json").read_text()
    decoder = json.JSONDecoder()
    result = {}
    while text.strip():
        text = text.lstrip()
        batch, end = decoder.raw_decode(text)
        text = text[end:]
        for row in batch["outputs"]:
            key = batch["label"], row["case"]
            if key in result:
                raise ValueError("duplicate captured wire response")
            if row["case"] == "key":
                # The peer receives a fresh scheduler request ID in each run.
                del row["owner"]
            result[key] = row
    if result.keys() != {(placement, case) for placement in ("baseline", "later-peer")
                         for case in ("key", "timestamp")}:
        raise ValueError("incomplete matched wire receipt")
    return result


def main():
    baseline, observed = (Path(arg) / "target" for arg in sys.argv[1:])
    if wire(baseline) != wire(observed):
        raise ValueError("observer changed matched wire receipt")
    ranks = {rank: compare(baseline, observed, rank) for rank in (0, 1)}
    print(json.dumps({"observer_fidelity": True, "ranks": ranks}, indent=2))


if __name__ == "__main__":
    main()
