"""Extend the proven position-15 family branch to an authenticated, ordered GDN cohort."""

import argparse
import json
import subprocess
from pathlib import Path
from prepare_qwen38_position15_window import checksum
from stage_qwen38_pos15_raw import once
from stage_qwen38_layer4_joint import stage as baseline
from stage_qwen38_gdn_segment_joint import build_contract
from assess_qwen38_gdn_segment_packet import COHORT_SHA, NEXT
from stage_qwen38_gdn_segment_packet import (
    check_extra,
    MODEL_CONFIG,
    MIDDLE_COHORT,
    MIDDLE_SCOPE,
    FINAL_SCOPE,
    FINAL_COHORT,
)
from assess_qwen38_gdn_segment_packet import MIDDLE_SHA, FINAL_SHA

PREDECESSOR = "ie026-q38-gdn56-campaign-5eclZvgo-target"
PREVIOUS_MANIFEST = "92ef9c54ad7c94994b56e0263eea34cbe5a0ea268f16111a52a7b9e049505d57"


MIDDLE_PREDECESSOR = "ie026-q38-gdn-cohort-campaign-3kCVD3bd-target"
MIDDLE_PREVIOUS_MANIFEST = (
    "6a4ec3fd5ada40ecb3700490399e00c1a633597899abe336ea2e13c1d4355ff4"
)


FINAL_PREDECESSOR = "ie026-q38-gdn-middle-campaign-s6uAg8Q7-target"
FINAL_PREVIOUS_MANIFEST = (
    "988aae31db4983aab35f4bd9d4a746f96e0b9588af170c4179bafa1f486750cd"
)


def require_middle(base):
    from assess_qwen38_segment_joint import grade

    path = base / "ie026-q38-gdn-middle-campaign-s6uAg8Q7/contract.json"
    if (
        checksum(path)
        != "029f0037c12d1178fddbf5d4913771d5e4f3dbfeafc78dcb19d7a6fd5b65d858"
    ):
        raise ValueError("historic middle contract changed")
    contract = json.loads(path.read_bytes())
    receipt = grade(
        base / FINAL_PREDECESSOR,
        base / "ie026-q38-gdn-middle-packet-pQ7u9LmE",
        contract,
        FINAL_PREVIOUS_MANIFEST,
        extra=MIDDLE_COHORT,
    )
    if not all(receipt["admitted"].values()) or [
        d["first_unequal"] for d in receipt["decoder"]
    ] != [32, 32]:
        raise ValueError("middle result does not justify final cohort")
    return contract


def extend(model, boundary, sites, contract, *, scope=None):
    check_extra(sites, MODEL_CONFIG, scope=scope)
    if not sites or set(contract) != set(map(str, sites)):
        raise ValueError("evidence inventory")
    if scope in (MIDDLE_SCOPE, FINAL_SCOPE):
        inherited = NEXT + (MIDDLE_COHORT if scope == FINAL_SCOPE else ())
        old = (5, 6, *inherited)
        model = once(
            model,
            f"segment_site=layer in {old!r} and",
            f"segment_site=layer in {(*old, *sites)!r} and",
        )
        selector = next(
            l
            for l in model.splitlines()
            if l.startswith("            segment_ref=") and not l.endswith("None")
        )
        expr = selector.split("segment_ref=", 1)[1]
        model = once(
            model,
            selector,
            f"            segment_ref=({expr}) if layer in {old!r} else {contract!r}[str(layer)][sr]",
        )
        model = once(
            model,
            f"if layer in {inherited!r}:",
            f"if layer in {(*inherited, *sites)!r}:",
        )
        for old in (
            ("1", "2", "4", "5", "6"),
            ("4", "5", "6"),
            (4, 5, 6),
            (2, 4, 5, 6),
        ):
            words = isinstance(old[0], str)
            prev = (*old, *(str(x) if words else x for x in inherited))
            new = (*prev, *(str(x) if words else x for x in sites))
            fmt = lambda seq: "(" + ",".join(json.dumps(x) for x in seq) + ")"
            boundary = once(boundary, fmt(prev), fmt(new))
        return model, boundary
    layers = (5, 6, *sites)
    model = once(
        model,
        "segment_site=layer in (5,6) and",
        f"segment_site=layer in {layers!r} and",
    )
    selector = next(
        l
        for l in model.splitlines()
        if l.startswith("            segment_ref=") and not l.endswith("None")
    )
    model = once(
        model,
        selector,
        selector + f" if layer in (5,6) else {contract!r}[str(layer)][sr]",
    )
    start = "            admitted=bool(admission.item())"
    model = once(
        model,
        start,
        start
        + """
            previous=frame["states"].get("segment_admission",{})
            blocked=next((key for key,receipt in previous.items() if not receipt["admitted"]),None)
            if blocked is not None: admitted=False""",
    )
    anchor = "            if not admitted and layer==5:"
    model = once(
        model,
        anchor,
        f"""            if layer in {sites!r}:
                frame["states"]["segment_admission"][str(layer)]["blocked_by"]=blocked
"""
        + anchor,
    )
    # Preserve group-level fences from the completed target, including L5 mandatory admission.
    for prev in (("1", "2", "4", "5", "6"), ("4", "5", "6"), (4, 5, 6), (2, 4, 5, 6)):
        compact = "(" + ",".join(json.dumps(x) for x in prev) + ")"
        additions = tuple(str(s) for s in sites) if isinstance(prev[0], str) else sites
        desired = "(" + ",".join(json.dumps(x) for x in (*prev, *additions)) + ")"
        boundary = once(boundary, compact, desired)
    return model, boundary


def stage(root, tools, sites, contract, *, scope=None):
    check_extra(sites, MODEL_CONFIG, scope=scope)
    final = scope == FINAL_SCOPE
    middle = scope == MIDDLE_SCOPE
    if final:
        require_middle(root.resolve().parent)
    root = root.resolve()
    predecessor = (
        root.parent
        / (
            FINAL_PREDECESSOR
            if final
            else MIDDLE_PREDECESSOR
            if middle
            else PREDECESSOR
        )
        / "target"
    )
    if checksum(predecessor / "inputs.sha256") != (
        FINAL_PREVIOUS_MANIFEST
        if final
        else MIDDLE_PREVIOUS_MANIFEST
        if middle
        else PREVIOUS_MANIFEST
    ):
        raise ValueError("wrong previous worker")
    subprocess.run(
        ["sha256sum", "--check", "--quiet", predecessor / "inputs.sha256"], check=True
    )
    baseline(root, tools)
    t = root / "target"
    model = t / "qwen_gdn_linear_attn.py"
    boundary = t / "ie026_gdn_boundary.py"
    oldm = predecessor / model.name
    oldb = predecessor / boundary.name
    if checksum(oldm) != (
        "c98c6e6043b85f310cbf55ef530ab56a729507bd96c59e693e9f71ca1500974d"
        if final
        else "93ddf6fb7109be6ec9c101b1a4e4c726a1120915a6d4fb8d68c42c370ba8a64d"
        if middle
        else "5ca23428b8a8b12f8376b4f5ef3f4de3663e6432671f37e3ac7ebf4afc5ab235"
    ) or checksum(oldb) != (
        "018e86b6e6e277cd2312454178ad6c3b5b51197db90d34ced5c4dba2eb779d48"
        if final
        else "4433b2725809dd3a298f9376753fcd78110772147c6509e897f4351cdb491964"
        if middle
        else "05d2e94d649acc4153c9d1ac9cfb07d069921aab4d202a062b6556da53f6851b"
    ):
        raise ValueError("inherited kernel custody")
    m, b = extend(oldm.read_text(), oldb.read_text(), sites, contract, scope=scope)
    mf = t / "inputs.sha256"
    paths = [Path(l.split("  ", 1)[1]) for l in mf.read_text().splitlines()]
    if not {model, boundary}.issubset(paths):
        raise ValueError("unsealed observer")
    for p, src in ((model, m), (boundary, b)):
        compile(src, str(p), "exec")
        p.write_text(src)
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fresh", "tools", "packet", "conv_json", "rec_json"):
        p.add_argument(name, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--middle-cohort", action="store_true")
    group.add_argument("--final-cohort", action="store_true")
    a = p.parse_args()
    sites = (
        FINAL_COHORT if a.final_cohort else MIDDLE_COHORT if a.middle_cohort else NEXT
    )
    c = build_contract(
        a.packet,
        json.loads(a.conv_json.read_bytes()),
        json.loads(a.rec_json.read_bytes()),
        extra=sites,
        manifest=FINAL_SHA
        if a.final_cohort
        else MIDDLE_SHA
        if a.middle_cohort
        else COHORT_SHA,
    )
    print(
        stage(
            a.fresh,
            a.tools.resolve(),
            sites,
            c,
            scope=FINAL_SCOPE
            if a.final_cohort
            else MIDDLE_SCOPE
            if a.middle_cohort
            else None,
        )
    )
