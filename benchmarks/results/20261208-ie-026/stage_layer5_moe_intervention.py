"""Stage a single layer-five MoE projection substitution from sealed evidence."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer5_moe_capture import replace_once


SITES = ("router", "shared-down_proj")


def layer6_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "93e59f91afbe875acc243685f8703887c514e2b50132cf162294276bb33b262e", (
        ('if layer in (1, 3, 4, 5) else set()', 'if layer in (1, 3, 4, 5, 6) else set()'),
        ('    receipt = json.loads(path.read_bytes())\n    allowed = set(MOE_PROJECTION_SHAPES)',
         """    raw = path.read_bytes()
    if layer == 6 and (path.is_symlink() or rank not in (0, 1)
                       or torch.distributed.get_world_size() != 2
                       or hashlib.sha256(raw).hexdigest() != os.getenv(f"RADIANCE_LAYER6_MOE_PLAN_RANK{rank}")):
        raise ValueError("layer-six MoE projection plan differs from sealed TP2 replay")
    receipt = json.loads(raw)
    allowed = set(MOE_PROJECTION_SHAPES)"""),
        ('        if capture and intervene:',
         """        if layer == 6:
            selected_site = os.getenv("RADIANCE_DIAGNOSTIC_LAYER6_MOE")
            intervene = selected_site is not None
            if intervene and selected_site != "shared-down_proj":
                raise ValueError("unexpected layer-six MoE intervention site")
        if capture and intervene:"""),
    ))


def layer7_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "6725e6f5dc45e5dbd6902112a2d0a279d0e719ac9fca8e7ec88e098661168f4d", (
        ('if layer == 6 and (path.is_symlink()', 'if layer in (6, 7) and (path.is_symlink()'),
        ('os.getenv(f"RADIANCE_LAYER6_MOE_PLAN_RANK{rank}")',
         'os.getenv(f"RADIANCE_LAYER{layer}_MOE_PLAN_RANK{rank}")'),
        ('    actual = apply_sealed_projection(operand, output, plan, start, FOCAL_PROMPT_SPAN, full=True)',
         """    target = output
    if layer == 7:
        mode = os.environ["RADIANCE_DIAGNOSTIC_LAYER7_MOE"]
        before = mix_digest(output)
        peer = mix_digest(output[:start]) if start else None
        if mode == "noop":
            target = output.clone()
    if layer == 7 and not plan["updates"]:
        actual = mix_digest(output[start:start + FOCAL_PROMPT_SPAN])
        if (mix_digest(operand) != plan["input_sha256"]
                or actual != plan["gate_sha256"] or actual != plan["expected_gate_sha256"]):
            raise ValueError("layer-seven identity plan differs from the sealed reference")
    else:
        actual = apply_sealed_projection(operand, target, plan, start, FOCAL_PROMPT_SPAN, full=True)
    if layer == 7 and ((mode == "noop" and mix_digest(output) != before)
                       or (start and mix_digest(output[:start]) != peer)):
        raise ValueError("layer-seven MoE trial changed the frozen stock or peer output")"""),
        ('"stock_output_sha256": plan["gate_sha256"], "canonical_output_sha256": actual}),',
         ''' "stock_output_sha256": plan["gate_sha256"], "canonical_output_sha256": actual,
                          **({"mode": mode, "live_output_sha256": mix_digest(output[start:start + FOCAL_PROMPT_SPAN]),
                              "peer_sha256": peer} if layer == 7 else {})}),'''.lstrip()),
        ('        if capture and intervene:',
         """        if layer == 7:
            mode = os.getenv("RADIANCE_DIAGNOSTIC_LAYER7_MOE")
            intervene = mode is not None
            if intervene and mode not in ("noop", "candidate"):
                raise ValueError("unexpected layer-seven MoE mode")
        if capture and intervene:"""),
        ('                    intervene_moe_projection(root, stage, module, operand, linear, rank, rows, start, layer=layer)',
         """                    intervene_moe_projection(root, stage, module, operand, linear, rank, rows, start, layer=layer)
                    if layer == 7:
                        tap(stage + "-effective", linear)"""),
    ))


def layer8_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "e87b4fd9053cbb161510ddddceab3995c3beb0821c64bb00377244f152bc5786", (
        ('if layer in (6, 7) and (path.is_symlink()', 'if layer in (6, 7, 8) and (path.is_symlink()'),
        ('if layer in (1, 3, 4, 5, 6) else set()', 'if layer in (1, 3, 4, 5, 6, 8) else set()'),
        ('if layer == 7:\n        mode = os.environ["RADIANCE_DIAGNOSTIC_LAYER7_MOE"]',
         'if layer in (7, 8):\n        mode = os.environ[f"RADIANCE_DIAGNOSTIC_LAYER{layer}_MOE"]'),
        ('if layer == 7 and ((mode', 'if layer in (7, 8) and ((mode'),
        ('if layer == 7 else {})}),', 'if layer in (7, 8) else {})}),'),
        ('if layer == 7:\n            mode = os.getenv("RADIANCE_DIAGNOSTIC_LAYER7_MOE")',
         'if layer in (7, 8):\n            mode = os.getenv(f"RADIANCE_DIAGNOSTIC_LAYER{layer}_MOE")'),
        ('layer in (1, 3, 4) and stage == "shared-gate"',
         'layer in (1, 3, 4, 8) and stage == "shared-gate"'),
        ('if layer == 7:\n                        tap(stage + "-effective", linear)',
         'if layer in (7, 8):\n                        tap(stage + "-effective", linear)'),
    ))


def layer9_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "0ef81eb9efbddd0a1164c2905a19977ab911a8a5105ae69987e9979747cadfbf", (
        ('if layer in (6, 7, 8) and (path.is_symlink()', 'if layer in (6, 7, 8, 9) and (path.is_symlink()'),
        ('if layer in (7, 8):\n        mode = os.environ', 'if layer in (7, 8, 9):\n        mode = os.environ'),
        ('if layer == 7 and not plan["updates"]:', 'if layer in (7, 9) and not plan["updates"]:'),
        ('if layer in (7, 8) and ((mode', 'if layer in (7, 8, 9) and ((mode'),
        ('if layer in (7, 8) else {})}),', 'if layer in (7, 8, 9) else {})}),'),
        ('if layer in (7, 8):\n            mode = os.getenv', 'if layer in (7, 8, 9):\n            mode = os.getenv'),
        ('if layer in (7, 8):\n                        tap(stage + "-effective", linear)',
         'if layer in (7, 8, 9):\n                        tap(stage + "-effective", linear)'),
    ))


def layer10_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "53628aab6f0621ed6e59aa4940c27cad6e3ee5d9d11802cb5b66d9df18144774", (
        ('if layer in (6, 7, 8, 9) and (path.is_symlink()', 'if layer in (6, 7, 8, 9, 10) and (path.is_symlink()'),
        ('if layer in (7, 8, 9):\n        mode = os.environ', 'if layer in (7, 8, 9, 10):\n        mode = os.environ'),
        ('if layer in (7, 8, 9) and ((mode', 'if layer in (7, 8, 9, 10) and ((mode'),
        ('if layer in (7, 8, 9) else {})}),', 'if layer in (7, 8, 9, 10) else {})}),'),
        ('if layer in (7, 8, 9):\n            mode = os.getenv', 'if layer in (7, 8, 9, 10):\n            mode = os.getenv'),
        ('if layer in (7, 8, 9):\n                        tap(stage + "-effective", linear)',
         'if layer in (7, 8, 9, 10):\n                        tap(stage + "-effective", linear)'),
        ('if layer in (1, 3, 4, 5, 6, 8) else set()', 'if layer in (1, 3, 4, 5, 6, 8, 10) else set()'),
        ('layer in (1, 3, 4, 8) and stage == "shared-gate"',
         'layer in (1, 3, 4, 8, 10) and stage == "shared-gate"'),
    ))


def layer11_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "6c31e61cb68fb8607d60f57acfd74a22f3956445dd135f4795892be681c5ec76", (
        ('if layer in (6, 7, 8, 9, 10) and (path.is_symlink()', 'if layer in (6, 7, 8, 9, 10, 11) and (path.is_symlink()'),
        ('if layer in (7, 8, 9, 10):\n        mode = os.environ', 'if layer in (7, 8, 9, 10, 11):\n        mode = os.environ'),
        ('if layer in (7, 9) and not plan["updates"]:', 'if layer in (7, 9, 11) and not plan["updates"]:'),
        ('if layer in (7, 8, 9, 10) and ((mode', 'if layer in (7, 8, 9, 10, 11) and ((mode'),
        ('if layer in (7, 8, 9, 10) else {})}),', 'if layer in (7, 8, 9, 10, 11) else {})}),'),
        ('if layer in (7, 8, 9, 10):\n            mode = os.getenv', 'if layer in (7, 8, 9, 10, 11):\n            mode = os.getenv'),
        ('if layer in (7, 8, 9, 10):\n                        tap(stage + "-effective", linear)',
         'if layer in (7, 8, 9, 10, 11):\n                        tap(stage + "-effective", linear)'),
    ))


def layer12_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "7ec049b1e83db7bbad79ef0be7875184f62c0c5af5380e802972ddcfed2830ce", (
        ('if layer in (6, 7, 8, 9, 10, 11) and (path.is_symlink()', 'if layer in (6, 7, 8, 9, 10, 11, 12) and (path.is_symlink()'),
        ('if layer in (7, 8, 9, 10, 11):\n        mode = os.environ', 'if layer in (7, 8, 9, 10, 11, 12):\n        mode = os.environ'),
        ('if layer in (7, 8, 9, 10, 11) and ((mode', 'if layer in (7, 8, 9, 10, 11, 12) and ((mode'),
        ('if layer in (7, 8, 9, 10, 11) else {})}),', 'if layer in (7, 8, 9, 10, 11, 12) else {})}),'),
        ('if layer in (7, 8, 9, 10, 11):\n            mode = os.getenv', 'if layer in (7, 8, 9, 10, 11, 12):\n            mode = os.getenv'),
        ('if layer in (7, 8, 9, 10, 11):\n                        tap(stage + "-effective", linear)',
         'if layer in (7, 8, 9, 10, 11, 12):\n                        tap(stage + "-effective", linear)'),
        ('if layer in (1, 3, 4, 5, 6, 8, 10) else set()', 'if layer in (1, 3, 4, 5, 6, 8, 10, 12) else set()'),
        ('layer in (1, 3, 4, 8, 10) and stage == "shared-gate"',
         'layer in (1, 3, 4, 8, 10, 12) and stage == "shared-gate"'),
    ))


def stage(source, target, replay, site, *, layer=5):
    expected_sites = (*SITES, "shared-gate") if layer in (7, 9, 11) else SITES
    if (layer not in (5, 6, 7, 8, 9, 10, 11, 12) or (layer == 6 and site != "shared-down_proj")
            or (layer in (7, 8, 9, 10, 11, 12) and site != "joint")):
        raise ValueError("unsupported scoped projection intervention")
    if ((layer not in (7, 8, 9, 10, 11, 12) and site not in SITES) or target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-moe-intervention-")):
        raise ValueError("intervention requires an explicit site and fresh sibling scratch")
    for run in (source, replay):
        if ((run / "exit-status.txt").read_text().strip() != "0"
                or not (run / "restored-stream.json").stat().st_size):
            raise ValueError("prerequisite run did not restore")
    evidence_file = "moe-assessment.json" if layer in (5, 8, 9, 10) else "assessment.json"
    evidence = json.loads((source / evidence_file).read_bytes())
    expected_source = evidence["run"] if layer == 6 else evidence["capture"]
    exact_wires = evidence["exact_wires"]
    if expected_source != source.name or exact_wires != 6:
        raise ValueError("stock witness did not reproduce six wires")
    if (replay / "results.jsons").stat().st_size > 512 * 1024:
        raise ValueError("oversized projection replay")
    replay_path = replay / "results.jsons"
    if layer == 6 and digest(replay_path) != "a51a74bcaff38e41cd32b7d69078955478530146a687e637024fddb38957edda":
        raise ValueError("layer-six MoE replay identity changed")
    if layer == 7 and (evidence["layer"] != 7 or evidence["exact_decoder_traces"] != 2
                       or digest(replay_path) != "5ca3f29c64435fb9eb36df8ea1a6fe8b00bcaed7ae4c826c938449d1ecc90bf8"):
        raise ValueError("layer-seven MoE replay or capture identity changed")
    if layer == 8 and (evidence["layer"] != 8 or evidence["exact_decoder_traces"] != 2
                       or digest(replay_path) != "0eefb70f7c49a670fa131b82662a6a510a947fa597d3ad1f8c1fac17036f51a0"):
        raise ValueError("layer-eight MoE replay or capture identity changed")
    if layer == 9 and (evidence["layer"] != 9 or evidence["exact_decoder_traces"] != 2
                       or digest(replay_path) != "a1a50da250d22c9ca66eeed247e1b4577a918646a39650172ca3b58a4cfe4036"):
        raise ValueError("layer-nine MoE replay or capture identity changed")
    if layer == 10 and (evidence["layer"] != 10 or evidence["exact_decoder_traces"] != 2
                        or digest(replay_path) != "76b2b463f9c893b443b4b91ddf872fe21a1a705d79e9bf8cb563aeb95e760f44"):
        raise ValueError("layer-ten MoE replay or capture identity changed")
    if layer == 11 and (evidence["layer"] != 11 or evidence["exact_decoder_traces"] != 2
                        or digest(replay_path) != "b7064c51db3288b8b6649c60a2dad666a53f4e0c9d3a5388797a24971e31d544"):
        raise ValueError("layer-eleven MoE replay or capture identity changed")
    if layer == 12 and (evidence["layer"] != 12 or evidence["exact_decoder_traces"] != 2
                        or digest(replay_path) != "950efbb54c2a07a9814cbd0522b581a1321d56a5f19462e9ecc53d533a62ca93"):
        raise ValueError("layer-twelve MoE replay or capture identity changed")
    remaining = replay_path.read_text().lstrip()
    decoder = json.JSONDecoder()
    inputs = copy_sealed_inputs(source, target)
    plan_paths = []
    for rank in (0, 1):
        record, end = decoder.raw_decode(remaining)
        remaining = remaining[end:].lstrip()
        plans = [item for item in record["sites"] if item["site"] in expected_sites]
        if (record["rank"] != rank or {item["site"] for item in plans} != set(expected_sites)
                or len(plans) != len(expected_sites)
                or any(not item["matched_focal_input_exact"] for item in plans)):
            raise ValueError("replayed plan rank, sites, or operand fidelity changed")
        if layer in (7, 8, 9, 10, 11, 12) and any(
            item["plan_status"] != "within-coordinate-bound"
            or {row["rows"] for row in item["full_intervention_plan"]} != {2164, 2292}
            or not all(case["stock_routes_matching"]["rocm-unquantized"] for case in item["cases"])
            for item in plans
        ):
            raise ValueError("joint MoE plan failed exact replay admission")
        relative = Path(f"observations/layer{layer}-moe-projection-plan-rank-{rank}.json")
        (target / relative).write_text(json.dumps({"rank": rank, "sites": plans}))
        inputs.append(relative)
        plan_paths.append(relative)
    if remaining:
        raise ValueError("unexpected additional rank replay")
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if observer not in inputs:
        raise ValueError("stock observer is outside the sealed inputs")
    observer_path = target / observer
    if layer == 6:
        layer6_observer(observer_path)
    elif layer == 7:
        layer7_observer(observer_path)
    elif layer == 8:
        layer8_observer(observer_path)
    elif layer == 9:
        layer9_observer(observer_path)
    elif layer == 10:
        layer10_observer(observer_path)
    elif layer == 11:
        layer11_observer(observer_path)
    elif layer == 12:
        layer12_observer(observer_path)
    else:
        if digest(observer_path) != "db4aac47b10d533ed028671d132a42f2b79ed2d153a14015edf882b89cb983c5":
            raise ValueError("stock observer differs from the authenticated capture")
        code = observer_path.read_text()
        anchors = (
            ('if layer in (1, 3, 4) else set()', 'if layer in (1, 3, 4, 5) else set()'),
            (
                '        intervene = layer in (0, 1, 3, 4) and '
                '(root / f"qsa-layer{layer}-moe-projection-intervene-enabled").is_file()',
                """        marker = root / f"qsa-layer{layer}-moe-projection-intervene-enabled"
            intervene = layer in (0, 1, 3, 4, 5) and marker.is_file()
            selected_site = None
            if layer == 5 and intervene:
                if marker.stat().st_size > 32 or torch.distributed.get_world_size() != 2:
                    raise ValueError("layer-five MoE intervention requires bounded TP2")
                selected_site = marker.read_text().strip()
                if selected_site not in {"router", "shared-down_proj"}:
                    raise ValueError("layer-five MoE intervention requires one selected site")""",
            ),
            (
                '                if (capture and stage in MOE_PROJECTION_SHAPES) or substitute:',
                '                substitute = substitute and (selected_site is None or stage == selected_site)\n'
                '                if (capture and stage in MOE_PROJECTION_SHAPES) or substitute:',
            ),
        )
        for original, replacement in anchors:
            if code.count(original) != 1:
                raise ValueError("sealed observer intervention anchor changed")
            code = code.replace(original, replacement)
        compile(code, str(observer_path), "exec")
        observer_path.write_text(code)
        guard = Path("shadow-helpers/hc_up_dense_live.py")
        guard_path = target / guard
        if (guard not in inputs
                or digest(guard_path) != "ab4baacab284df09f16366b8363561f009ad661abd3fdc763004018a5ef21acd"):
            raise ValueError("unexpected frozen causal-prefix guard")
        plan_digests = (
            "48e6989dd2b6c8300a766efc1dcfd42ef451ddd605b044959ed76a9811253592",
            "9b11aeeeb26dbbedc325f97d934b41755acad2876fb55eb832be2c07f727f1bc",
        )
        for rank, expected in enumerate(plan_digests):
            if digest(target / f"observations/layer5-moe-projection-plan-rank-{rank}.json") != expected:
                raise ValueError("layer-five intervention plan differs from the authenticated replay")
        code = guard_path.read_text()
        anchor = '    layer5 = "qsa-layer5-gdn-qkvz-intervene-enabled"\n'
        if code.count(anchor) != 1:
            raise ValueError("ambiguous frozen causal-prefix guard anchor")
        owned_marker = f"""    moe5 = "qsa-layer5-moe-projection-intervene-enabled"
        if markers == PREFIX_CORRECTIONS | {{continuation, qkv, mlp, moe, layer4, qkvz, mlp4, moe4, layer5, moe5}}:
            mode = root / moe5
            if mode.is_symlink() or mode.stat().st_size > 32 or mode.read_text().strip() != {site!r}:
                raise ValueError("unexpected layer-five projection intervention mode")
            for rank, expected in enumerate({plan_digests!r}):
                plan = root / f"layer5-moe-projection-plan-rank-{{rank}}.json"
                if (plan.is_symlink() or not plan.is_file() or plan.stat().st_size > 128 * 1024
                        or sha256(plan.read_bytes()).hexdigest() != expected):
                    raise ValueError("layer-five projection plan differs from the sealed recipe")
            markers = markers - {{moe5}}
    """
        code = code.replace(anchor, anchor + owned_marker)
        compile(code, str(guard_path), "exec")
        guard_path.write_text(code)
    for relative in ("run.sh", "target/compose.yml"):
        path = target / relative
        code = path.read_text()
        old_name = source.name + "-target"
        if code.count(old_name) != 1:
            raise ValueError("ambiguous stock container identity")
        code = code.replace(old_name, target.name + "-target")
        if relative == "target/compose.yml":
            for mount in (
                "/observations:/radiance-observer",
                "/ie026_qwen4_prefill_boundary.py:/usr/local/lib/python3.14/dist-packages/ie026_qwen4_prefill_boundary.py:ro",
            ):
                if code.count(str(source) + mount) != 1:
                    raise ValueError(f"unexpected sealed mount {mount}")
            code = code.replace(str(source) + "/", str(target) + "/")
            if str(source) + "/" in code:
                raise ValueError("compose retains a stock scratch mount")
            if layer in (6, 7, 8, 9, 10, 11, 12):
                anchor = "    environment:\n"
                if code.count(anchor) != 1:
                    raise ValueError("ambiguous layer-six intervention environment")
                mode = "noop" if layer in (7, 8, 9, 10, 11, 12) else site
                environment = f"      RADIANCE_DIAGNOSTIC_LAYER{layer}_MOE: {mode}\n"
                for rank, plan in enumerate(plan_paths):
                    environment += f"      RADIANCE_LAYER{layer}_MOE_PLAN_RANK{rank}: {digest(target / plan)}\n"
                code = code.replace(anchor, anchor + environment)
        if relative == "run.sh":
            anchor = f'touch "$r/observations/qsa-layer{layer}-moe-operands-enabled"'
            if code.count(anchor) != 1:
                raise ValueError("ambiguous stock capture marker")
            marker = '$r/observations/qsa-layer5-moe-projection-intervene-enabled'
            code = code.replace(anchor, f'echo {site} > "{marker}"' if layer == 5 else "")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


def stage_joint_candidate(noop, target, *, layer=7):
    if layer not in (7, 8, 9, 10, 11, 12):
        raise ValueError("unsupported joint MoE candidate layer")
    expected_readbacks = 10 if layer in (8, 10, 12) else 15
    if (noop.parent != target.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-moe-intervention-candidate-")):
        raise ValueError("joint candidate requires fresh sibling scratch")
    if (noop / "exit-status.txt").read_text().strip() != "0" or not (
        noop / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("joint MoE no-op did not restore")
    proof = json.loads((noop / "assessment.json").read_bytes())
    if ((proof["run"], proof["mode"]) != (noop.name, "noop")
            or len(proof["wires"]) != 6 or [row["rank"] for row in proof["ranks"]] != [0, 1]
            or any(row["readbacks"] != expected_readbacks or len(row["waves"]) != 6 for row in proof["ranks"])):
        raise ValueError("joint MoE no-op did not prove serving fidelity")
    inputs = copy_sealed_inputs(noop, target)
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = replace_once(path.read_text(), noop.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            code = replace_once(code, f"RADIANCE_DIAGNOSTIC_LAYER{layer}_MOE: noop",
                                f"RADIANCE_DIAGNOSTIC_LAYER{layer}_MOE: candidate")
            if code.count(str(noop) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected joint MoE observation mount")
            code = code.replace(str(noop) + "/", str(target) + "/")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


def stage_layer7_candidate(noop, target):
    return stage_joint_candidate(noop, target, layer=7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("site", choices=(*SITES, "joint"))
    parser.add_argument("--layer", type=int, choices=(5, 6, 7, 8, 9, 10, 11, 12), default=5)
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.target.resolve(strict=True),
          args.replay.resolve(strict=True), args.site, layer=args.layer)
