"""Seal the staged HC-up comparator without changing the layer-six serving output."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


WEIGHT = "9851528d1b4850245b239d4e6f7d02d9306eac2bb05551457c3133f28331af42"
GEOMETRY = [[2164, 0], [2164, 0], [2164, 0], [2168, 4], [2292, 128], [2292, 128]]


def references(path):
    if not 0 < path.stat().st_size <= 2 * 1024**2:
        raise ValueError("unexpected native HC-up replay evidence size")
    pending = path.read_text().lstrip()
    decoder = json.JSONDecoder()
    ranks = []
    for rank in (0, 1):
        row, end = decoder.raw_decode(pending)
        pending = pending[end:].lstrip()
        screen = row["partitioned_exact_screen"]
        plans = row["full_intervention_plan"]
        if ((row["rank"], row["site"], row["geometry"], row["weight_sha256"])
                != (rank, "layer6-attention", GEOMETRY, WEIGHT)
                or len(row["observations"]) != 6
                or any(not sample["exact_stock_replay"] for sample in row["observations"])
                or not screen["matched_focal_output_exact"] or not screen["exact_sample_and_invariance_passed"]
                or {plan["rows"] for plan in plans} != {2164, 2292}
                or len(plans) != 2
                or {item["rows"] for item in screen["comparisons"]} != {2164, 2292}
                or len(screen["comparisons"]) != 2
                or any(not c["permutation_equal"] or c["exact_word_mismatches"] or c["held_out_mismatches"]
                       or c["checked_words"] <= 0 or c["held_out_words"] < 64 for c in screen["comparisons"])):
            raise ValueError("layer-six staging requires exact stock and independent comparator replay")
        ranks.append({"rank": rank, "weight_sha256": WEIGHT, "screen": screen,
                      "plans": [{key: plan[key] for key in ("rows", "start", "span", "input_sha256", "gate_sha256")}
                                for plan in plans]})
    if pending:
        raise ValueError("native HC-up replay contains extra ranks")
    return ranks


def stage(source, replay, target):
    if (target.parent != source.parent or replay.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer6-hcup-noop-")):
        raise ValueError("staged HC-up no-op needs fresh sibling scratch")
    for run in (source, replay):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (run / "restored-stream.json").stat().st_size:
            raise ValueError("HC-up prerequisites did not restore")
    evidence = json.loads((source / "assessment.json").read_bytes())
    if evidence["run"] != source.name or evidence["wires_exact"] != 6:
        raise ValueError("HC-up operand capture did not reproduce six wires")
    ranks = references(replay / "results.jsons")
    inputs = copy_sealed_inputs(source, target)
    relative = Path("observations/layer6-attention-staged-reference.json")
    reference = target / relative
    reference.write_text(json.dumps({"capture": source.name, "replay": replay.name, "ranks": ranks}))
    inputs.append(relative)
    helper = Path("layer5_staged_live.py")
    hook = Path("hooks/layer5-staged-combine.py")
    if not {helper, hook} <= set(inputs):
        raise ValueError("staged HC-up modules are outside the sealed inputs")
    anchor = '            if mlp_history_layer == 5 and history_site == "attention":'
    rewrite(target / hook, "22f0b2b6f5233c1cfd0a14ceb166c818d5f587de16b1de346ed6423e6f00377c", ((
        anchor,
        '''            if mlp_history_layer == 6 and history_site == "attention":
                from layer5_staged_live import apply
                apply(lowrank, gate, self.input_mix_weight_up.weight, mlp_history_positions, site="layer6-attention")
''' + anchor,
    ),))
    (target / helper).write_bytes(Path(__file__).with_name(helper.name).read_bytes())
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("ambiguous source HC-up experiment identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            anchor = "    environment:\n"
            if (code.count(str(source) + "/observations:/radiance-observer") != 1
                    or code.count(anchor) != 1):
                raise ValueError("unexpected HC-up mount or environment")
            code = code.replace(str(source) + "/", str(target) + "/")
            code = code.replace(anchor, anchor + "      RADIANCE_DIAGNOSTIC_LAYER6_ATTENTION_STAGED: noop\n"
                                + f"      RADIANCE_DIAGNOSTIC_LAYER6_ATTENTION_REFERENCE: {digest(reference)}\n")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


def stage_candidate(noop, target):
    if (target.parent != noop.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer6-hcup-candidate-")):
        raise ValueError("staged HC-up candidate needs fresh sibling scratch")
    if (noop / "exit-status.txt").read_text().strip() != "0" or not (
        noop / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("staged HC-up no-op did not restore")
    proof = json.loads((noop / "assessment.json").read_bytes())
    if (proof["run"] != noop.name or proof["mode"] != "noop" or proof["site"] != "layer6-attention"
            or len(proof["wires"]) != 6 or [row["rank"] for row in proof["ranks"]] != [0, 1]
            or any([(r["rows"], r["start"]) for r in rank["receipts"]] != [tuple(pair) for pair in GEOMETRY]
                   or any(r["first_decoder_change_vs_stock"] is not None for r in rank["receipts"])
                   for rank in proof["ranks"])):
        raise ValueError("staged HC-up no-op evidence is incomplete")
    inputs = copy_sealed_inputs(noop, target)
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(noop.name + "-target") != 1:
            raise ValueError("ambiguous no-op experiment identity")
        code = code.replace(noop.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            mode = "RADIANCE_DIAGNOSTIC_LAYER6_ATTENTION_STAGED: noop"
            if (code.count(str(noop) + "/observations:/radiance-observer") != 1
                    or code.count(mode) != 1):
                raise ValueError("unexpected no-op mount or mode")
            code = code.replace(str(noop) + "/", str(target) + "/")
            code = code.replace(mode, mode.replace("noop", "candidate"))
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replay", type=Path)
    modes.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    source, target = (path.resolve(strict=True) for path in (args.source, args.target))
    if args.candidate:
        stage_candidate(source, target)
    else:
        stage(source, args.replay.resolve(strict=True), target)
