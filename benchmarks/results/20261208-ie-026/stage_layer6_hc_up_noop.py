"""Seal the staged HC-up comparator without changing the layer-six serving output."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


SITES = {
    "layer12-mlp": ("9fa663c6cd09d99c3446ef2489ba65f70959dd88fb0749d215c204ed854e593e",
                    "751a8e461c1610535269b13c3f51fe3167e8de57369c738f3d645ec05639ffe4"),
    "layer12-attention": ("2dc42cd8a15fd79a16ca69b68ae3403403e5644f1d4eddfe7d7c2337b70cb8d4",
                          "1a286930f20eb5dd9d179a9ddb0e155332f8134dc41687cac3ac7fd2b9060713"),
    "layer11-mlp": ("bfebc66d2de86256b38d188e331b4e849e01a87954eef87fb15e9bf2bb47e48a",
                    "d66ce9cb9a3712e3db9d4143097f456b4a40335af8213597b7dd621e6834c4ad"),
    "layer11-attention": ("75c66e05f0bb875b4bb7793804e39877d719812546c89183f039d6bf8c33d7f1",
                          "0c5f21107cab245ab2d27df510345dcc4b0bfd54a2e8de905234d6b646eb9624"),
    "layer10-mlp": ("04ac6a9a6b00a1a76c678515fafa493c8dd22fc6813cc9fee0289d8a98d67101",
                    "a7c702d5da1b466a2676c193f583c3ae65e8cb18e6bfc75f9b3738b5f80a280e"),
    "layer10-attention": ("b178644d7e1e47396d522175693aa3e2e638fab5e0e04e8e3854d3fb01b1873a",
                          "940158b79c9781eebbbbde91d8bd1ac9a5588563bd991059f68f16e5248dc766"),
    "layer9-mlp": ("6cabda820974d004535cc18d0cf3cf1b7286188380eab3b1f737aa8075b5df00",
                   "e25d0055391dffeda2d5e6c38294615a456ce16bfbc7f04a8fe3b48b144c2959"),
    "layer9-attention": ("63dd6c3f53b98f90b74fb9bb4b9a6692365708729b86c6848f075a1723366a9e",
                         "f2d67137c343b0faf78d499c68f3eefba4a03fd67d96ab19def04205d884266e"),
    "layer8-mlp": ("e3ca95fede48f6278228b5b7f716423bef1bcc4c9f413d7a81b56d0495354fed",
                   "f0cc84c580b6f91ce62e7130c50e749ab97b321c39e801538ea1af4af38831c0"),
    "layer8-attention": ("471c21a9ce057c996ae0c66c0bc63889724243ef2f8a0c6e15a6294b37455dfa",
                         "3bc95cdba5676b22b180b556aaec0dee9c3f33f2f554fe5a284ce66b5243f9cf"),
    "layer7-mlp": ("4ff14455f07dd7226e3227c9efd6f113d8b07251b50aa57d4c71ee9d4b8ebcdc",
                   "36fdd61b4d580221b0c8e49790164315d1468854b8f29d6bfd1b2aaf794e2214"),
    "layer7-attention": ("7af857dff7f82a162f982b451a76f6f94eff15e1d222386f9aa9c1ba36b6091c",
                         "4bc199a3f9598e64e86b12593966b3771d83b542f8fabcafd1ca894fbaca7f79"),
    "layer6-attention": ("9851528d1b4850245b239d4e6f7d02d9306eac2bb05551457c3133f28331af42",
                         "22f0b2b6f5233c1cfd0a14ceb166c818d5f587de16b1de346ed6423e6f00377c"),
    "layer6-mlp": ("0583428c94d359692776fd3011e3b61967c68d4f56678317158505b077419a4a",
                   "6e4a7f5246bb3abf4cd22cfc91638784d14e5c9b737dc029f8304acf626a62b7"),
}
GEOMETRY = [[2164, 0], [2164, 0], [2164, 0], [2168, 4], [2292, 128], [2292, 128]]


def references(path, site):
    weight, _ = SITES[site]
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
                != (rank, site, GEOMETRY, weight)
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
        ranks.append({"rank": rank, "weight_sha256": weight, "screen": screen,
                      "plans": [{key: plan[key] for key in ("rows", "start", "span", "input_sha256", "gate_sha256")}
                                for plan in plans]})
    if pending:
        raise ValueError("native HC-up replay contains extra ranks")
    return ranks


def stage(source, replay, target, *, site="layer6-attention"):
    label, family = site.split("-", 1)
    layer = int(label.removeprefix("layer"))
    lane = f"{label}-hcup" if family == "attention" else f"{site}-hcup"
    environment = "RADIANCE_DIAGNOSTIC_" + site.replace("-", "_").upper()
    if (target.parent != source.parent or replay.parent != source.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-{lane}-noop-")):
        raise ValueError("staged HC-up no-op needs fresh sibling scratch")
    for run in (source, replay):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (run / "restored-stream.json").stat().st_size:
            raise ValueError("HC-up prerequisites did not restore")
    evidence = json.loads((source / "assessment.json").read_bytes())
    if evidence["run"] != source.name or evidence["wires_exact"] != 6:
        raise ValueError("HC-up operand capture did not reproduce six wires")
    if site in ("layer7-mlp", "layer8-mlp", "layer9-mlp", "layer10-mlp", "layer11-mlp", "layer12-mlp") and (len(evidence["ranks"]) != 2 or any(
        len(rank["waves"]) != 6 or any(
            wave["first_difference"] != "combine-up" for wave in rank["waves"][4:]
        ) for rank in evidence["ranks"]
    )):
        raise ValueError(f"{site} HC-up is not the authenticated open boundary")
    if site in ("layer8-attention", "layer9-attention", "layer10-attention", "layer11-attention", "layer12-attention") and (len(evidence["ranks"]) != 2 or any(
        len(rank["hc_waves"]) != 6 or any(
            wave["first_observed_difference"] != "combine-up" for wave in rank["hc_waves"][4:]
        ) for rank in evidence["ranks"]
    )):
        raise ValueError("attention HC-up is not the authenticated open boundary")
    if site == "layer9-attention" and digest(replay / "results.jsons") != (
        "009cf61d0605ca061ee5c964c6ab04ff0855849ed5ad8ef1ae1a1b19c764add8"
    ):
        raise ValueError("layer-nine HC-up replay differs from the sealed evidence")
    if site == "layer9-mlp" and digest(replay / "results.jsons") != (
        "fa960202add0c0bb9fea148fde20c524085755ee081da6b3fee2e496ec963584"
    ):
        raise ValueError("layer-nine MLP HC-up replay differs from the sealed evidence")
    if site == "layer10-attention" and digest(replay / "results.jsons") != (
        "a5aecd2a9b7159689bc989790e0647baf443b43ec948ddb77f539d11154bb6be"
    ):
        raise ValueError("layer-ten HC-up replay differs from the sealed evidence")
    if site == "layer10-mlp" and digest(replay / "results.jsons") != (
        "cd75389f5d998baec0933cabd94b983dddbff34cfa824af99238522338f9732b"
    ):
        raise ValueError("layer-ten MLP HC-up replay differs from the sealed evidence")
    if site == "layer11-attention" and digest(replay / "results.jsons") != (
        "0fbbf722fc40ba1d07cc70849810f1fcd24617cf686202e848a5f6d45b131a38"
    ):
        raise ValueError("layer-eleven HC-up replay differs from the sealed evidence")
    if site == "layer11-mlp" and digest(replay / "results.jsons") != "e6eea6a6e2d09e2a97e0b69651afdb5e89379e00bdd2a6083f8a20aa07e55e87":
        raise ValueError("layer-eleven MLP HC-up replay differs from the sealed evidence")
    if site == "layer12-attention" and digest(replay / "results.jsons") != "c7bfc598fd97ce00ec79306f51c4d303e5df6774e3f16a9c028fb3e5076eed5e":
        raise ValueError("layer-twelve HC-up replay differs from the sealed evidence")
    if site == "layer12-mlp" and digest(replay / "results.jsons") != "22266e520460411e9a5b91d764fe7017298e9b1b65aa1070e3f27e437d236199":
        raise ValueError("layer-twelve MLP HC-up replay differs from the sealed evidence")
    ranks = references(replay / "results.jsons", site)
    inputs = copy_sealed_inputs(source, target)
    relative = Path(f"observations/{site}-staged-reference.json")
    reference = target / relative
    reference.write_text(json.dumps({"capture": source.name, "replay": replay.name, "ranks": ranks}))
    inputs.append(relative)
    helper = Path("layer5_staged_live.py")
    hook = Path("hooks/layer5-staged-combine.py")
    if not {helper, hook} <= set(inputs):
        raise ValueError("staged HC-up modules are outside the sealed inputs")
    anchor = '            if mlp_history_layer == 5 and history_site == "attention":'
    rewrite(target / hook, SITES[site][1], ((
        anchor,
        f'''            if mlp_history_layer == {layer} and history_site == {family!r}:
                from layer5_staged_live import apply
                apply(lowrank, gate, self.input_mix_weight_up.weight, mlp_history_positions, site={site!r})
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
            code = code.replace(anchor, anchor + f"      {environment}_STAGED: noop\n"
                                + f"      {environment}_REFERENCE: {digest(reference)}\n")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


def stage_candidate(noop, target, *, site="layer6-attention"):
    label, family = site.split("-", 1)
    lane = f"{label}-hcup" if family == "attention" else f"{site}-hcup"
    environment = "RADIANCE_DIAGNOSTIC_" + site.replace("-", "_").upper()
    if (target.parent != noop.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-{lane}-candidate-")):
        raise ValueError("staged HC-up candidate needs fresh sibling scratch")
    if (noop / "exit-status.txt").read_text().strip() != "0" or not (
        noop / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("staged HC-up no-op did not restore")
    proof = json.loads((noop / "assessment.json").read_bytes())
    if (proof["run"] != noop.name or proof["mode"] != "noop" or proof["site"] != site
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
            mode = f"{environment}_STAGED: noop"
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
    parser.add_argument("--site", choices=tuple(SITES), default="layer6-attention")
    args = parser.parse_args()
    source, target = (path.resolve(strict=True) for path in (args.source, args.target))
    if args.candidate:
        stage_candidate(source, target, site=args.site)
    else:
        stage(source, args.replay.resolve(strict=True), target, site=args.site)
