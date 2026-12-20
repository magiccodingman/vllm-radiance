"""Locate the earliest measured layer-zero GDN difference on a held-out history."""

import argparse
import json
from pathlib import Path

from assess_qwen38_gdn0 import rows
from assess_qwen38_holdout_decoder import grade as grade_decoder, require
from assess_qwen38_native_verifier import load_steps

STAGES = ("input", "qkvz", "ba", "convolution_split", "core", "z", "norm", "output")


def selected_sites(frame, position):
    index = frame["positions"].index(position)
    return {name: [plane[index] if plane is not None else None for plane in planes]
            for name, planes in frame["rows"].items()}


def grade(root, decoder_root, gdn_reference=None):
    decoder = grade_decoder(root)
    frozen = grade_decoder(decoder_root)
    require(decoder["wire_controls"] == frozen["wire_controls"] and decoder["ranks"] == frozen["ranks"],
            "GDN observer changed the captured layer-level result")
    result = {}
    for rank in (0, 1):
        native = [load_steps(root, mode, rank) for mode in ("control", "mtp")]
        for mode, steps in zip(("control", "mtp"), native, strict=True):
            require(steps == load_steps(decoder_root, mode, rank),
                    "GDN observer changed raw verifier tensors")
        serial, mtp = (rows(root, mode, rank) for mode in ("control", "mtp"))
        rank_rows = []
        for position in decoder["ranks"][rank]["rows"]:
            index = position["output_offset"]
            logical = position["context_position"]
            a, b = serial[index], mtp[0 if index == 0 else 1]
            left, right = (selected_sites(frame, logical) for frame in (a, b))
            common = [site for site in STAGES if site in left and site in right]
            require({"input", "qkvz", "ba", "core", "z", "norm", "output"}.issubset(common),
                    "incomplete layer-zero GDN observation")
            exact = {site: left[site] == right[site] for site in common}
            convolution = {}
            if gdn_reference is not None and index > 0:
                for site, channels in (("convolution_operands", ("history", "weights", "bias")),
                                       ("convolution_split", ("q", "k", "v"))):
                    require(site in left and site in right and len(left[site]) == len(right[site]) == 3,
                            f"incomplete {site} observation")
                    require(all(x is not None for x in (*left[site][:2], *right[site][:2]))
                            and (site != "convolution_split" or None not in (*left[site], *right[site])),
                            f"missing required {site} fingerprint")
                    convolution[site] = {
                        name: x == y for name, x, y in zip(channels, left[site], right[site], strict=True)
                    }
            rank_rows.append({"position": logical, "stages_exact": exact,
                              "missing_common_stages": [site for site in STAGES if site not in common],
                              "first_unequal_observed_stage": next((s for s in common if not exact[s]), None),
                              **convolution,
                              "state_sites": {"serial": list(a["states"]), "mtp": list(b["states"])}})
        result[rank] = rank_rows
    if gdn_reference is not None:
        previous = json.loads(gdn_reference.read_bytes())
        require(previous["reference_run"] == decoder_root.name, "baseline decoder run changed")
        for rank, current in result.items():
            for row, old in zip(current, previous["ranks"][str(rank)], strict=True):
                require(row["position"] == old["position"] and row["state_sites"] == old["state_sites"]
                        and all(row["stages_exact"].get(k) == v for k, v in old["stages_exact"].items()),
                        "new convolution instrumentation changed a prior GDN comparison")
    return {"run": root.name, "reference_run": decoder_root.name,
            "restored_stream": decoder["restored_stream"], "ranks": result,
            **({"gdn_reference_run": previous["run"]} if gdn_reference is not None else {})}

def grade_intervened(root, frozen):
    decoder = grade_decoder(root, intervention_reference=frozen)
    result = []
    for rank_report in decoder["ranks"]:
        rank = rank_report["rank"]
        traces = []
        for mode in ("control", "mtp"):
            for name in (f"rank{rank}", f"layers-rank{rank}", f"gdn0-rank{rank}"):
                relative = Path("capture") / mode / f"{name}.jsonl"
                require((root / relative).read_bytes() == (frozen / relative).read_bytes(),
                        f"frozen native or layer-zero trace changed: {relative}")
            traces.append(rows(root, mode, rank))
        for item in rank_report["rows"]:
            if item["first_unequal_layer"] != 0:
                continue
            position = item["context_position"]
            matched = []
            for arm in traces:
                (frame,) = (frame for frame in arm.values() if position in frame["positions"])
                matched.append(selected_sites(frame, position))
            serial, verifier = matched
            require(all(stage in serial and stage in verifier for stage in STAGES),
                    "missing an instrumented layer-zero stage")
            stages = {stage: serial[stage] == verifier[stage] for stage in STAGES}
            operands = "convolution_operands"
            require(all(len(arm[operands]) == 3 and None not in arm[operands][:2]
                        for arm in (serial, verifier)), "incomplete convolution operands")
            operand_matches = dict(zip(("history", "weights", "bias"), (
                a == b for a, b in zip(serial[operands], verifier[operands], strict=True)
            ), strict=True))
            result.append({**item, "rank": rank, "stages_exact": stages,
                           "convolution_operands_exact": operand_matches,
                           "first_unequal_observed_stage": next(
                               (stage for stage, equal in stages.items() if not equal), None
                           )})
    require({(row["rank"], row["context_position"]) for row in result}
            == {(rank, position) for rank in (0, 1) for position in (13, 14)},
            "missing the retained later-row discriminator")
    return {"run": root.name, "reference": frozen.name,
            "restored_stream": decoder["restored_stream"], "later_rows": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("decoder_root", type=Path)
    parser.add_argument("--gdn-reference", type=Path)
    parser.add_argument("--intervened", action="store_true")
    args = parser.parse_args()
    if args.intervened:
        if args.gdn_reference is not None:
            parser.error("--intervened uses the exact frozen two-arm run as its reference")
        result = grade_intervened(args.root, args.decoder_root)
    else:
        result = grade(args.root, args.decoder_root, args.gdn_reference)
    print(json.dumps(result, indent=2))
