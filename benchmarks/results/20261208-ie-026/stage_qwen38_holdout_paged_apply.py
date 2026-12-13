"""Use the paged shadow only for the authenticated held-out verifier row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_committed_attention import read_stage
from stage_qwen38_holdout_recurrent import replace


def stage(source, passive, shadow):
    fidelity = json.loads((passive / "passive-fidelity.json").read_text())
    assessment = json.loads((shadow / "attention-assessment.tmp").read_text())
    comparison = fidelity["comparisons"][0]
    if (comparison["candidate"] != passive.name or not comparison["wire_exact"]
            or not all(rank["decoder_trace_exact"] and all(row["logits_exact"] for row in rank["positions"])
                       for rank in comparison["ranks"])
            or not all(assessment["fidelity"]["mtp"].values())):
        raise ValueError("missing strict passive serial or verifier fidelity")
    refs = {}
    for rank in (0, 1):
        serial = read_stage(passive, "control", rank, start=12)
        verifier = read_stage(shadow, "mtp", rank, start=12)
        if (serial["qkv"] != verifier["qkv"]
                or serial["core"]["inputs"] != verifier["core"]["inputs"]
                or serial["core"]["output"] != verifier["core"]["paged"]
                or verifier["core"]["output"] == verifier["core"]["paged"]):
            raise ValueError("the paged intervention witness changed")
        refs[rank] = {key: verifier[key] for key in ("qkv", "core")}
    text = source.read_text()
    manifest = (shadow / "target/inputs.sha256").read_text().splitlines()
    if f"{sha256(source.read_bytes()).hexdigest()}  {source.resolve()}" not in manifest:
        raise ValueError("shadow observer source drifted")
    anchor = '                                stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])'
    text = replace(text, anchor, anchor + '''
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
                                return replacement''')
    text += f"\nHOLDOUT_PAGED_REFS = {refs!r}\n"
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "passive", "shadow"):
        parser.add_argument(name, type=Path)
    print(stage(**vars(parser.parse_args())), end="")
