"""Stage the sealed layer-six focal QKVZ comparator in serving no-op mode."""

import argparse
import json
from pathlib import Path

from seal_gdn_qkvz_reference import seal
from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


def extend_layer8_intervention(boundary, gdn):
    rewrite(boundary, "e759cfed2d8092376075073b9bc597027c64565f9df9cb170f6f0601db6812ad", (
        ('layer not in (4, 5, 6) or', 'layer not in (4, 5, 6, 8) or'),
        ('    if layer == 6:\n        mode = os.getenv("RADIANCE_DIAGNOSTIC_LAYER6_QKVZ")',
         '    if layer in (6, 8):\n        mode = os.getenv(f"RADIANCE_DIAGNOSTIC_LAYER{layer}_QKVZ")'),
        ('if layer == 6 and (rank not in (0, 1)', 'if layer in (6, 8) and (rank not in (0, 1)'),
        ('os.getenv(f"RADIANCE_LAYER6_QKVZ_PLAN_RANK{rank}")',
         'os.getenv(f"RADIANCE_LAYER{layer}_QKVZ_PLAN_RANK{rank}")'),
        ('if layer in (5, 6) else {})', 'if layer in (5, 6, 8) else {})'),
    ))
    if digest(gdn) != "380e17355fc7ff55b8f045dcc4190e3e62b3cfe9f47631875086cbf49c1a54f1":
        raise ValueError("unexpected installed layer-eight GDN source")
    anchor = 'if any(f".layers.{layer}." in "." + self.prefix for layer in (4, 5, 6)):'
    code = gdn.read_text()
    if code.count(anchor) != 2:
        raise ValueError("unexpected installed GDN hook geometry")
    code = code.replace(anchor, anchor.replace("(4, 5, 6)", "(4, 5, 6, 8)"))
    compile(code, str(gdn), "exec")
    gdn.write_text(code)


def extend_late_intervention(boundary, gdn, layer):
    boundary_sha, gdn_sha = {
        9: ("0817c84e9d0011f8d7ce6b814b7d61332bbca14bf1615ecbd367f78979101df3",
            "d309be3f979b07066af5a1935f754b48be8e7b222dda535febb32ac8f340c48a"),
        12: ("a2ca5a3ab1d86d7e22759d5dfc733a5c9cfc38ff78a984370a7c24667bcda6f4",
             "e70c6c862ce44ead6fc025bd45f69462cb300fa4e5f8df279b490038ddb1f6b4"),
        10: ("81b0e9cf48c2d8760bcd37ccad03809748a283fe82aa66b83ce1095eb5a71d59",
             "077020ad23d873352baa243d7f1b704f6dc4a64594169231456e78b2d53a534c"),
    }[layer]
    previous = {9: "8", 10: "8, 9", 12: "8, 9, 10"}[layer]
    following = f"{previous}, {layer}"
    rewrite(boundary, boundary_sha, (
        (f'layer not in (4, 5, 6, {previous}) or', f'layer not in (4, 5, 6, {following}) or'),
        (f'if layer in (6, {previous}):\n        mode =', f'if layer in (6, {following}):\n        mode ='),
        (f'if layer in (6, {previous}) and (rank not in', f'if layer in (6, {following}) and (rank not in'),
        (f'if layer in (5, 6, {previous}) else {{}})', f'if layer in (5, 6, {following}) else {{}})'),
    ))
    geometry = f"(4, 5, 6, {previous})"
    anchor = 'if any(f".layers.{layer}." in "." + self.prefix for layer in ' + geometry + '):'
    code = gdn.read_text()
    if digest(gdn) != gdn_sha or code.count(anchor) != 2:
        raise ValueError("unexpected installed late-layer GDN hooks")
    code = code.replace(anchor, anchor.replace(geometry, f"(4, 5, 6, {following})"))
    compile(code, str(gdn), "exec")
    gdn.write_text(code)


def stage(source, replay, target, *, layer=6):
    if (target.parent != source.parent or replay.parent != source.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-qkvz-noop-")):
        raise ValueError("QKVZ no-op requires fresh sibling scratch")
    for run in (source, replay):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (run / "restored-stream.json").stat().st_size:
            raise ValueError("QKVZ prerequisite did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if (proof["run"] != source.name or proof["exact_probe_off_wires"] != 6
            or proof["exact_decoder_traces"] != 2 or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or any(w["first_difference"] != "qkvz" for rank in proof["ranks"] for w in rank["waves"][4:])):
        raise ValueError("QKVZ is not the authenticated open layer-six boundary")
    screen = replay / "results.json"
    if not 0 < screen.stat().st_size <= 1024 * 1024:
        raise ValueError("invalid QKVZ replay receipt size")
    if layer == 9 and digest(screen) != "d7c156425b829e671b8b21741e3e6949cbc663636c66a96190e0b236c5aac062":
        raise ValueError("layer-nine QKVZ replay differs from the sealed evidence")
    if layer == 10 and digest(screen) != "f0988cbfbc763ffb426854ed21ed339bf28ba7d9ef7600cd73059fb8ed17c10f":
        raise ValueError("layer-ten QKVZ replay differs from the sealed evidence")
    if layer == 12 and digest(screen) != "de6d40af9cdfa34111d5032b0fd99a5b4a872224b2810e9a2acd871da03ca0d0":
        raise ValueError("layer-twelve QKVZ replay differs from the sealed evidence")
    inputs = copy_sealed_inputs(source, target)
    seal(source, json.loads(screen.read_bytes()), target / "observations", layer)
    plans = [Path(f"observations/layer{layer}-gdn-qkvz-plan-rank-{rank}.json") for rank in (0, 1)]
    plan_digests = [digest(target / path) for path in plans]
    inputs.extend(plans)
    boundary = Path("ie026_qwen4_prefill_boundary.py")
    gdn = Path("hooks/gdn.py")
    if not {boundary, gdn} <= set(inputs):
        raise ValueError("QKVZ observers are outside the sealed inputs")
    if layer in (9, 10, 12):
        extend_late_intervention(target / boundary, target / gdn, layer)
    elif layer == 8:
        extend_layer8_intervention(target / boundary, target / gdn)
    else:
        rewrite(target / boundary, "be08bde2670e02231ed1575679c604b170683cd9063add432a435f5f68aaba32", (
            ('''    if (layer not in (4, 5) or f".layers.{layer}." not in "." + prefix or rows == 2168
                or not (root / f"qsa-layer{layer}-gdn-qkvz-intervene-enabled").is_file()):
            return
        mode = "candidate"
        if layer == 5:''',
             '''    if layer not in (4, 5, 6) or f".layers.{layer}." not in "." + prefix or rows == 2168:
            return
        if layer == 6:
            mode = os.getenv("RADIANCE_DIAGNOSTIC_LAYER6_QKVZ")
            if mode is None:
                return
            if mode not in ("noop", "candidate"):
                raise ValueError("unknown layer-six QKVZ trial mode")
        else:
            if not (root / f"qsa-layer{layer}-gdn-qkvz-intervene-enabled").is_file():
                return
            mode = "candidate"
        if layer == 5:'''),
            ('''    receipt = json.loads(path.read_bytes())
        planned = {p["rows"]: p for p in receipt["geometries"]}''',
             '''    raw = path.read_bytes()
        if layer == 6 and (rank not in (0, 1) or torch.distributed.get_world_size() != 2
                           or hashlib.sha256(raw).hexdigest() != os.getenv(f"RADIANCE_LAYER6_QKVZ_PLAN_RANK{rank}")):
            raise ValueError("layer-six QKVZ plan differs from sealed TP2 replay")
        receipt = json.loads(raw)
        planned = {p["rows"]: p for p in receipt["geometries"]}'''),
            ('''if layer == 5 else {})}), file=out)''', '''if layer in (5, 6) else {})}), file=out)'''),
        ))
        path = target / gdn
        if digest(path) != "53431f7a8a2d5405f0c61da8cc2959230c748b0748573609f00fcfb4e134e0d8":
            raise ValueError("unexpected installed GDN source")
        anchor = 'if any(f".layers.{layer}." in "." + self.prefix for layer in (4, 5)):'
        code = path.read_text()
        if code.count(anchor) != 2:
            raise ValueError("unexpected GDN projection hooks")
        code = code.replace(anchor, anchor.replace("(4, 5)", "(4, 5, 6)"))
        compile(code, str(path), "exec")
        path.write_text(code)
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected source QKVZ runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            anchor = "    environment:\n"
            if code.count(str(source) + "/observations:/radiance-observer") != 1 or code.count(anchor) != 1:
                raise ValueError("unexpected source QKVZ mount or environment")
            code = code.replace(str(source) + "/", str(target) + "/")
            additions = f"      RADIANCE_DIAGNOSTIC_LAYER{layer}_QKVZ: noop\n"
            for rank, checksum in enumerate(plan_digests):
                additions += f"      RADIANCE_LAYER{layer}_QKVZ_PLAN_RANK{rank}: {checksum}\n"
            code = code.replace(anchor, anchor + additions)
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )
    (target / "plan-proof.json").write_text(json.dumps({"sealed_plan_sha256_by_rank": plan_digests}))


def stage_candidate(noop, target, *, layer=6):
    if (target.parent != noop.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-qkvz-candidate-")):
        raise ValueError("QKVZ candidate requires fresh sibling scratch")
    if (noop / "exit-status.txt").read_text().strip() != "0" or not (
        noop / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("QKVZ no-op did not restore")
    proof = json.loads((noop / "assessment.json").read_bytes())
    if (proof["run"] != noop.name or (proof["layer"], proof["mode"]) != (layer, "noop")
            or len(proof["wires"]) != 6 or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or any(len(rank["readbacks"]) != 5 or len(rank["downstream"]) != 6
                   or any(w["first_decoder_change_vs_control"] is not None for w in rank["downstream"])
                   for rank in proof["ranks"])):
        raise ValueError("layer-six QKVZ no-op did not prove fidelity")
    inputs = copy_sealed_inputs(noop, target)
    (target / "plan-proof.json").write_bytes((noop / "plan-proof.json").read_bytes())
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(noop.name + "-target") != 1:
            raise ValueError("unexpected QKVZ no-op runner identity")
        code = code.replace(noop.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            mode = f"RADIANCE_DIAGNOSTIC_LAYER{layer}_QKVZ: noop"
            if code.count(str(noop) + "/observations:/radiance-observer") != 1 or code.count(mode) != 1:
                raise ValueError("unexpected layer-six QKVZ mounts or mode")
            code = code.replace(str(noop) + "/", str(target) + "/")
            code = code.replace(mode, f"RADIANCE_DIAGNOSTIC_LAYER{layer}_QKVZ: candidate")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--candidate", action="store_true")
    parser.add_argument("--layer", type=int, choices=(6, 8, 9, 10, 12), default=6)
    args = parser.parse_args()
    source, target = (path.resolve(strict=True) for path in (args.source, args.target))
    if args.candidate:
        stage_candidate(source, target, layer=args.layer)
    else:
        stage(source, args.replay.resolve(strict=True), target, layer=args.layer)
