"""Require frozen controls before evaluating canonical QKVZ propagation."""
import argparse
import json
from pathlib import Path

from assess_layer2_gdn_boundary import capture, compare, wire
from assess_layer2_conv_boundary import varying


def assess(previous, current, mode, oracle):
    results = {}
    original_wire, observed_wire = wire(previous), wire(current)
    if mode != "canonical" and original_wire != observed_wire:
        raise ValueError(f"{mode} changed the archived wire")
    for rank in (0, 1):
        records = capture(current, "qkvz-causal", rank)
        expected = oracle[str(rank)]
        if any(x["mode"] != mode or x["rows"] != expected["rows"] for x in records):
            raise ValueError("QKVZ experiment omitted a placement or reported the wrong intervention")
        if capture(previous, "qkvz-layer2", rank) != capture(current, "qkvz-layer2", rank):
            raise ValueError("QKVZ stock operands or outputs changed during admission")
        if mode != "canonical":
            compare(previous, current, rank)
            for name in ("gdn-recurrence", "gdn-conv"):
                a, b = (capture(root, name, rank) for root in (previous, current))
                if name == "gdn-conv":
                    for row in a+b:
                        row.pop("observer_allocated_bytes")
                else:
                    # The previous capture independently bound each slot to
                    # its focal sequence. Cache reset reassigns physical slots.
                    for row in a+b:
                        if row.pop("focal_state_slot") <= 0 or not row["has_initial_state"]:
                            raise ValueError("invalid recurrent ownership in control")
                if a != b:
                    raise ValueError(f"{mode} changed the archived {name} proof")
            continue
        if any(x["output_sha256"] != expected["canonical_sha256"] for x in records):
            raise ValueError("applied QKVZ output is not the independent reference")
        a,b=(capture(path, "early-producers", rank) for path in (previous,current))
        for old,new in zip(a,b,strict=True):
            for key,value in old["stages"].items():
                if key.startswith(("0:","1:")) or key in ("2:entry","2:post-ple","2:attention-input","2:gdn-full-input"):
                    if new["stages"].get(key)!=value:
                        raise ValueError(f"QKVZ intervention changed an upstream producer at {key}")
        left,right=(row["stages"] for row in b)
        conv_a,conv_b=capture(current,"gdn-conv",rank)
        spans_a,spans_b=(row["spans"] for row in capture(current,"producer-spans",rank))
        rec_a,rec_b=capture(current,"gdn-recurrence",rank)
        results[rank]=dict(pre_conv_differing_rows=len(varying(conv_a["input_hashes"],conv_b["input_hashes"])),
                           post_conv_differing_rows=len(varying(spans_a["2:actual-post-conv"],spans_b["2:actual-post-conv"])),
                           recurrence_inputs={name:len(varying(rec_a["row_hashes"][name], rec_b["row_hashes"][name]))
                                              for name in ("q","k","v","g","beta")},
                           sampled_remaining={k:sum(x!=y for x,y in zip(left[k],right[k],strict=True))
                                              for k in left if k.startswith(("2:","3:"))})
    return dict(mode=mode, control_passed=True, ranks=results,
                stock_wire_matches={str(k):original_wire[k]==observed_wire[k] for k in observed_wire})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous",type=Path)
    parser.add_argument("current",type=Path)
    parser.add_argument("mode",choices=("disabled","noop","canonical"))
    args=parser.parse_args()
    oracle=json.loads((args.current/"oracle-summary.json").read_text())
    result=assess(args.previous/"target",args.current/"target",args.mode,oracle)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
