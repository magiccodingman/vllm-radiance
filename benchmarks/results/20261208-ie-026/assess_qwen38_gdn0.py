"""Classify layer-zero differences at authenticated natural verifier rows."""
import argparse
import json
from pathlib import Path

from assess_qwen38_native_verifier import load_steps
from assess_qwen38_decoder_prefix import compare as compare_layers

STAGES=("input","qkvz","ba","core","z","norm","output")


def rows(root, mode, rank, *, layer=0):
    p=root/"capture"/mode/f"gdn{layer}-rank{rank}.jsonl"
    records=[json.loads(x) for x in p.read_text().splitlines()]
    if any(r["rank"]!=rank for r in records) or len(records)!=len({r["step"] for r in records}):
        raise ValueError("invalid GDN rank/step binding")
    return {r["step"]:r for r in records}


def matched(root, rank, require_convolution_split=False, require_history=False):
    modes=("control","mtp")
    native=[load_steps(root,m,rank) for m in modes]
    captures=[rows(root,m,rank) for m in modes]
    ref={r["position"]:(step["step"],r["token"]) for step in native[0] for r in step["rows"]}
    out={}
    for step in native[1]:
        for value in step["rows"]:
            pos=value["position"]
            if pos not in ref or value["token"]!=ref[pos][1]:
                break
            if pos not in (13,14,26):
                continue
            if pos in out:
                raise ValueError("duplicate matched GDN row")
            cases=[frame[index] for frame,index in zip(captures,(ref[pos][0],step["step"]),strict=True)]
            by_site=[]
            for case in cases:
                i=case["positions"].index(pos)
                by_site.append({site:[plane[i] if plane is not None else None for plane in planes]
                                for site,planes in case["rows"].items()})
            diff={site:by_site[0][site]==by_site[1][site] for site in STAGES if all(site in arm for arm in by_site)}
            if not {"input","qkvz","ba"}.issubset(diff):
                raise ValueError("could not observe the matching GDN projection boundary")
            if require_convolution_split and pos in (14, 26):
                split = [x.get("convolution_split") for x in by_site]
                if any(parts is None or len(parts) != 3 or None in parts for parts in split):
                    raise ValueError("missing a complete convolution Q/K/V comparison")
                diff["convolution_split"] = [
                    a == b for a, b in zip(*split, strict=True)
                ]
            if require_history and pos in (14, 26):
                operands = [arm.get("convolution_operands") for arm in by_site]
                if any(parts is None or len(parts) != 3 or None in parts[:2] for parts in operands):
                    raise ValueError("missing authenticated convolution inputs")
                diff["convolution_operands"] = dict(zip(
                    ("history", "weight", "bias"),
                    (a == b for a, b in zip(*operands, strict=True)), strict=True,
                ))
            state_names=[list(z["states"]) for z in cases]
            state_equal=None
            if all(len(names)==1 for names in state_names):
                a,b=(z["states"][names[0]] for z,names in zip(cases,state_names,strict=True))
                state_equal={"conv_storage_shape_exact":a["conv_columns"]==b["conv_columns"],
                             "whole_conv_slot_exact":a["conv_slot"]==b["conv_slot"],
                             "serial_state_matches_any_verifier_slot":any(x in b["recurrent_slots"] for x in a["recurrent_slots"]),
                             "verifier_accepted_counts":b["accepted"]}
            out[pos]={"stage_exact":diff,"paths":state_names,"observed_sites":[list(x) for x in by_site],
                      "state_candidate_comparison":state_equal}
    if set(out)!={13,14,26}:
        raise ValueError("missing natural first-token and divergence controls")
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("--require-convolution-split", action="store_true")
    parser.add_argument("--require-history", action="store_true")
    args = parser.parse_args()
    report = {}
    for rank in (0, 1):
        if compare_layers(args.old, args.live, rank) != compare_layers(args.old, args.old, rank):
            raise ValueError("GDN instrumentation changed the layer-level witness")
        report[rank] = matched(args.live, rank, args.require_convolution_split, args.require_history)
    print(json.dumps(report,indent=2))
