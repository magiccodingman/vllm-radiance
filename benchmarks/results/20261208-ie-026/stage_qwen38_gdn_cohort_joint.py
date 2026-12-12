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
from stage_qwen38_gdn_segment_packet import check_extra, MODEL_CONFIG

PREDECESSOR = "ie026-q38-gdn56-campaign-5eclZvgo-target"
PREVIOUS_MANIFEST = "92ef9c54ad7c94994b56e0263eea34cbe5a0ea268f16111a52a7b9e049505d57"


def extend(model, boundary, sites, contract):
    check_extra(sites, MODEL_CONFIG)
    if not sites or set(contract) != set(map(str, sites)):
        raise ValueError("evidence inventory")
    layers = (5, 6, *sites)
    model = once(
        model,
        "segment_site=layer in (5,6) and",
        f"segment_site=layer in {layers!r} and",
    )
    selector = next(
        l for l in model.splitlines() if l.startswith("            segment_ref={")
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


def stage(root, tools, sites, contract):
    root = root.resolve()
    predecessor = root.parent / PREDECESSOR / "target"
    if checksum(predecessor / "inputs.sha256") != PREVIOUS_MANIFEST:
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
    if (
        checksum(oldm)
        != "5ca23428b8a8b12f8376b4f5ef3f4de3663e6432671f37e3ac7ebf4afc5ab235"
        or checksum(oldb)
        != "05d2e94d649acc4153c9d1ac9cfb07d069921aab4d202a062b6556da53f6851b"
    ):
        raise ValueError("inherited kernel custody")
    m, b = extend(oldm.read_text(), oldb.read_text(), sites, contract)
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
    a = p.parse_args()
    c = build_contract(
        a.packet,
        json.loads(a.conv_json.read_bytes()),
        json.loads(a.rec_json.read_bytes()),
        extra=NEXT,
        manifest=COHORT_SHA,
    )
    print(stage(a.fresh, a.tools.resolve(), NEXT, c))
