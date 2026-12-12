"""Capture both genuine verifier packets in the next two-layer GDN segment."""

import argparse
import json
import subprocess
from pathlib import Path
from prepare_qwen38_position15_window import checksum
from stage_qwen38_later_family_live import stage as live
from stage_qwen38_next_conv import stage as passive
from stage_qwen38_pos15_raw import once


MODEL_CONFIG = Path("/nvme/lexar-2/ai/models/Qwen3.8-27B-FP8-Qwen/config.json")


FIRST_COHORT = (8, 9, 10, 12, 13, 14)
MIDDLE_COHORT = (16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30)
MIDDLE_SCOPE = "position15-gdn16-through30"


FINAL_COHORT = (
    32,
    33,
    34,
    36,
    37,
    38,
    40,
    41,
    42,
    44,
    45,
    46,
    48,
    49,
    50,
    52,
    53,
    54,
    56,
    57,
    58,
    60,
    61,
    62,
)
FINAL_SCOPE = "position15-gdn32-through62"


def check_extra(extra, config, *, scope=None):
    if scope is not None and (
        {MIDDLE_SCOPE: MIDDLE_COHORT, FINAL_SCOPE: FINAL_COHORT}.get(scope)
        != tuple(extra)
    ):
        raise ValueError("out of named GDN cohort scope")
    if not extra:
        return
    if (
        checksum(config)
        != "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc"
    ):
        raise ValueError("unverified architecture descriptor")
    kinds = json.loads(config.read_text())["text_config"]["layer_types"]
    if (
        len(kinds) != 64
        or tuple(sorted(set(extra))) != tuple(extra)
        or (len(extra) > 6 and scope is None)
        or any(i <= 6 or i >= 64 or kinds[i] != "linear_attention" for i in extra)
    ):
        raise ValueError(
            "cohort must contain at most six ordered, distinct later GDN layers"
        )


def stage(root, tools, extra=(), *, scope=None):
    check_extra(extra, MODEL_CONFIG, scope=scope)
    if scope in (MIDDLE_SCOPE, FINAL_SCOPE):
        extra = (
            FIRST_COHORT
            + (MIDDLE_COHORT if scope == FINAL_SCOPE else ())
            + tuple(extra)
        )
    root = root.resolve()
    if root.exists():
        raise ValueError("fresh verifier root required")
    conv = tools / "qwen38-pos15-layer4-conv-contract.json"
    if (
        checksum(conv)
        != "93184f633fdd360b900ef4a99d5adf56f7b53e2814b7e38658fff54941790309"
    ):
        raise ValueError("prior source contract differs")
    passive("mtp", root, tools / "layer2-joint-contract.json")
    live(root, "mtp", json.loads(conv.read_bytes()))
    target = root / "target"
    b = target / "ie026_gdn_boundary.py"
    m = target / "radiance_gdn_observed.py"
    expected = tools.parent / "ie026-q38-l4-convlive-mtp-6e5bdc72/target"
    if any(checksum(p) != checksum(expected / p.name) for p in (b, m)):
        raise ValueError("original packet source mismatch")
    boundary = once(
        b.read_text(),
        '("1","2","4","5") if capture_only',
        '("1","2","4","5","6") if capture_only',
    )
    boundary = once(boundary, "if layer not in (2,4):", "if layer not in (2,4,5,6):")
    packet = once(
        m.read_text(), "hit[2] in (2,4) else None", "hit[2] in (2,4,5,6) else None"
    )
    if extra:
        add = ",".join(map(str, extra))
        sites = ",".join(f'"{i}"' for i in extra)
        boundary = once(
            boundary,
            '("1","2","4","5","6") if capture_only',
            f'("1","2","4","5","6",{sites}) if capture_only',
        )
        boundary = once(
            boundary, "if layer not in (2,4,5,6):", f"if layer not in (2,4,5,6,{add}):"
        )
        packet = once(
            packet,
            "hit[2] in (2,4,5,6) else None",
            f"hit[2] in (2,4,5,6,{add}) else None",
        )
    mf = target / "inputs.sha256"
    paths = [Path(l.split("  ", 1)[1]) for l in mf.read_text().splitlines()]
    if not {m, b}.issubset(paths):
        raise ValueError("unsealed modules")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    for p, v in ((m, packet), (b, boundary)):
        compile(v, str(p), "exec")
        p.write_text(v)
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    p.add_argument("tools", type=Path)
    p.add_argument("--extra", nargs="+", type=int, default=[])
    p.add_argument("--scope", choices=[MIDDLE_SCOPE, FINAL_SCOPE])
    a = p.parse_args()
    print(stage(a.fresh, a.tools, tuple(a.extra), scope=a.scope))
