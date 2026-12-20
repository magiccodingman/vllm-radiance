"""Use the paged shadow only for the authenticated held-out verifier row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_committed_attention import read_stage
from stage_qwen38_holdout_recurrent import replace


def stage(source, passive, shadow, layer=3):
    if layer == 3:
        fidelity = json.loads((passive / "passive-fidelity.json").read_text())
        assessment = json.loads((shadow / "attention-assessment.tmp").read_text())
        comparison = fidelity["comparisons"][0]
        eligible = comparison["candidate"] == passive.name and comparison["wire_exact"] and all(
            rank["decoder_trace_exact"] and all(row["logits_exact"] for row in rank["positions"])
            for rank in comparison["ranks"]
        ) and all(assessment["fidelity"]["mtp"].values())
    elif layer in (15, 19, 23, 27, 31):
        assessment = json.loads((shadow / "shadow-grade.json").read_text())
        if layer in (23, 27, 31):
            if passive.resolve() != shadow.resolve():
                raise ValueError(f"layer {layer} requires the combined passive and shadow run")
            passive_grade = assessment
        else:
            receipt = "attention.json" if layer == 19 else "attention-grade.json"
            passive_grade = json.loads((passive / receipt).read_text())
        eligible = (
            assessment["run"] == shadow.name and passive_grade["run"] == passive.name
            and all(grade["observer_fidelity"] and grade["restored_stream"]["done"]
                    and grade["layer"] == layer and [row["rank"] for row in grade["ranks"]] == [0, 1]
                    for grade in (assessment, passive_grade))
            and all(row["paged_shadow"] == {"matches_serial": True, "matches_verifier": False}
                    for row in assessment["ranks"])
        )
    else:
        assessment = json.loads((shadow / ("attention-grade.json" if layer == 11 else "attention-assessment.json")).read_text())
        eligible = (layer in (7, 11) and passive.resolve() == shadow.resolve()
                    and assessment["frozen_trace_exact"] and assessment["layer"] == layer
                    and all(all(row["fp8_cache_exact"].values()) for row in assessment["ranks"]))
    if not eligible:
        raise ValueError("missing strict passive serial or verifier fidelity")
    refs = {}
    for rank in (0, 1):
        serial = read_stage(passive, "control", rank, start=12, layer=None if layer == 3 else layer)
        verifier = read_stage(shadow, "mtp", rank, start=12, layer=None if layer == 3 else layer)
        if (serial["qkv"] != verifier["qkv"]
                or serial["core"]["inputs"] != verifier["core"]["inputs"]
                or serial["core"]["output"] != verifier["core"]["paged"]
                or verifier["core"]["output"] == verifier["core"]["paged"]):
            raise ValueError("the paged intervention witness changed")
        if layer in (15, 19, 23, 27, 31):
            for root, mode in ((passive, "control"), (shadow, "mtp")):
                path = root / "capture" / mode / f"attention12-layer{layer}-rank{rank}.jsonl"
                if sha256(path.read_bytes()).hexdigest() != assessment["ranks"][rank]["capture_sha256"][mode]:
                    raise ValueError("graded attention receipt drifted")
        refs[rank] = {key: verifier[key] for key in ("qkv", "core")}
    text = source.read_text()
    manifest = (shadow / "target/inputs.sha256").read_text().splitlines()
    if f"{sha256(source.read_bytes()).hexdigest()}  {source.resolve()}" not in manifest:
        raise ValueError("shadow observer source drifted")
    from textwrap import dedent, indent

    helper = "\ndef " + {11: "observe_layer_eleven_attention", 15: "observe_layer_fifteen_attention", 19: "observe_layer_nineteen_attention",
                         23: "observe_layer_twenty_three_attention",
                         27: "observe_layer_twenty_seven_attention",
                         31: "observe_layer_thirty_one_attention"}.get(
        layer, "observe_successor_attention")
    prefix, editable = ("", text) if layer == 3 else text.split(helper, 1)
    anchor, = (line for line in editable.splitlines()
               if line.lstrip() == 'stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])')
    whitespace = anchor[:len(anchor) - len(anchor.lstrip())]
    reference = "HOLDOUT_PAGED_REFS" if layer == 3 else f"HOLDOUT_PAGED_LAYER{layer}_REFS"
    apply = '''
                                if role != "mtp" or packet != [12, 13, 14, 15]:
                                    raise ValueError("unexpected paged intervention owner")
                                if stages != HOLDOUT_PAGED_REFS[rank]:
                                    raise ValueError("paged intervention operands, cache or oracle changed")
                                replacement = output.clone()
                                replacement[0].copy_(result.reshape_as(output)[0])
                                if not torch.equal(replacement[1:], output[1:]):
                                    raise ValueError("paged intervention changed peer rows")
                                stages[site]["applied"] = dict(peers_exact=True,
                                                                focal=fingerprints(replacement, [0]))
                                return replacement'''
    replacement = anchor + "\n" + indent(dedent(apply).replace("HOLDOUT_PAGED_REFS", reference), whitespace).rstrip()
    editable = replace(editable, anchor, replacement)
    text = editable if layer == 3 else prefix + helper + editable
    text += f"\n{reference} = {refs!r}\n"
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "passive", "shadow"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(3, 7, 11, 15, 19, 23, 27, 31), default=3)
    print(stage(**vars(parser.parse_args())), end="")
