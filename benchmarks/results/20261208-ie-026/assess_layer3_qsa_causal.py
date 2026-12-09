"""Check archived controls and separate QSA projection from downstream drift."""

import argparse
import json
from pathlib import Path

from assess_layer2_gdn_boundary import PACKED, wire


def capture(root, name, rank):
    nested = root / "captures"
    path = (nested if nested.is_dir() else root) / f"{name}-rank{rank}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if tuple(row["packed"] for row in rows) != PACKED or any(row["rank"] != rank for row in rows):
        raise ValueError("unexpected rank or placement in " + name)
    return rows


def summarize(previous, current, mode):
    baseline, observed = wire(previous), wire(current)
    if mode != "canonical" and baseline != observed:
        raise ValueError(f"{mode} changed the frozen wire")
    for key in baseline:
        if any(baseline[key][f] != observed[key][f] for f in ("prompt_sha256","cached","committed","finish")):
            raise ValueError("different prompt, cache or completion geometry")
    manifest = json.loads((current/"qsa3-manifest.json").read_text())
    summary = {}
    for rank in (0, 1):
        if capture(previous, "layer3-operands", rank) != capture(current, "layer3-operands", rank):
            raise ValueError("layer-3 stock operands changed before admission")
        receipts = capture(current, "qsa3-causal", rank)
        if any(x["mode"] != mode or x["rows"] != 9 for x in receipts):
            raise ValueError("incomplete QSA causal placement pair")
        old_result = capture(previous, "early-producers", rank)
        live_result = capture(current, "early-producers", rank)
        for old,new in zip(old_result,live_result,strict=True):
            for key, values in old["stages"].items():
                if (mode != "canonical" or key.startswith(("0:","1:","2:")) or
                        key in ("3:entry","3:post-ple","3:attention-input")) and new["stages"][key] != values:
                    raise ValueError(f"QSA {mode} changed frozen producer stage {key}")
        old_raw = capture(previous, "layer3-operands", rank)
        if mode == "canonical":
            sha = manifest["rank_summaries"][str(rank)]["affected_reference_sha256"]
            if any(x["selected_sha256"] != sha for x in receipts):
                raise ValueError("live selected rows did not match the certificate")
            if receipts[0]["full_focal"] != receipts[1]["full_focal"]:
                raise ValueError("layer-3 QSA raw output parity failed after substitution")
        else:
            for before, after in zip(old_raw, receipts, strict=True):
                if after["full_focal"] != {piece:before["rows"][f"raw-{piece}"] for piece in ("q","k")}:
                    raise ValueError("disabled/no-op changed layer-3 projection output")
            if capture(previous, "layer7-operands", rank) != capture(current, "layer7-operands", rank):
                raise ValueError("disabled/no-op changed layer-7 operands")
        a,b = capture(current, "layer7-operands", rank)
        summary[rank] = dict(layer3_outputs_exact=receipts[0]["full_focal"]==receipts[1]["full_focal"],
                             layer7_input_equal=a["rows"]["input"] == b["rows"]["input"],
                             layer7_raw_q_equal=a["rows"]["raw-q"] == b["rows"]["raw-q"],
                             layer7_raw_k_equal=a["rows"]["raw-k"] == b["rows"]["raw-k"])
    return dict(mode=mode,ranks=summary,
                matches_previous_wire={str(k): baseline[k]==observed[k] for k in baseline},
                timestamp_placement_exact=observed[("baseline","timestamp")]==observed[("later-peer","timestamp")])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("current",type=Path)
    p.add_argument("mode",choices=("disabled","noop","canonical"))
    args=p.parse_args()
    print(json.dumps(summarize(args.baseline,args.current,args.mode),indent=2))
