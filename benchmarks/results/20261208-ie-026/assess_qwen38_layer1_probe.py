"""Require exact historical worker streams before comparing the two layer-one observations."""

import argparse, json
from pathlib import Path
from prepare_qwen38_position15_window import checksum
from assess_qwen38_position15 import read

ROLES = {
    "control": (
        "ie026-q38-pos15-joint-CMrDdME9",
        "da3fff5b5ef7807b59fb269d8ac5a601518aae2b2b08bf0c83d7124954226af6",
    ),
    "mtp": (
        "ie026-qwen38-first-on-b-KtslkZwK",
        "b369fe008f7043da920834d9b420ca9a74c9ee8f8ac0f9ef6e13ce2db1dd1aee",
    ),
}


def verify(root, role):
    root = root.resolve()
    old, sha = ROLES[role]
    old = root.parent / old
    mf = root / "target/inputs.sha256"
    if checksum(mf) != sha:
        raise ValueError("wrong staged manifest")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        if checksum(Path(p)) != h:
            raise ValueError("input changed")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or stream["done"] is not True
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
        or read(root / f"{role}.json") != read(old / f"{role}.json")
    ):
        raise ValueError("wire or restoration changed")
    cap = root / "capture" / role
    rows = []
    for rank in (0, 1):
        for k in ("rank", "layers-rank", "gdn0-rank"):
            name = f"{k}{rank}.jsonl"
            if read(cap / name) != read(old / "capture" / role / name):
                raise ValueError("historical native stream changed")
        capture = read(cap / f"layer1-rank{rank}.jsonl")
        if (
            len(capture) != (2 if role == "control" else 1)
            or not all(x == capture[0] for x in capture)
            or (
                capture[0]["role"],
                capture[0]["rank"],
                capture[0]["position"],
                capture[0]["index"],
            )
            != (role, rank, 15, int(role == "mtp"))
        ):
            raise ValueError("focal binding or repeat mismatch")
        row = capture[0]
        if "effective_entry" not in row["states"] or "conv_current" not in row["rows"]:
            raise ValueError("missing effective-state ownership or convolution row")
        rows.append(row)
    return rows


def stages(r):
    result = []

    def mod(k):
        m = r["modules"][k]
        result.extend(
            [(k + ".inputs", (m["args"], m["kwargs"])), (k + ".output", m["out"])]
        )

    mod("input_norm")
    for key in (
        "input",
        "qkvz",
        "ba",
        "conv_current",
        "convolution_operands",
        "convolution_split",
    ):
        result.append((key, r["rows"][key]))
    result.append(("effective_entry", r["states"]["effective_entry"]))
    for key in ("core", "z", "norm", "output"):
        result.append((key, r["rows"][key]))
    mod("post_norm")
    mod("mlp_gate_up")
    mod("mlp_down")
    mod("mlp")
    return dict(result)


def assess(target, verifier=None):
    a = verify(target, "control")
    if verifier is None:
        return {"target_admitted": True, "ranks": len(a)}
    b = verify(verifier, "mtp")
    out = []
    for i, (l, r) in enumerate(zip(a, b, strict=True)):
        lhs = stages(l)
        rhs = stages(r)
        exact = {k: v == rhs[k] for k, v in lhs.items()}
        out.append(
            {
                "rank": i,
                "stage_equal": exact,
                "first_reported_difference": next(
                    (k for k, x in exact.items() if not x), None
                ),
                "convolution_inputs_equal": all(
                    exact[k] for k in ("conv_current", "convolution_operands")
                ),
                "recurrence_entry_equal": exact["effective_entry"],
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("mtp", type=Path, nargs="?")
    a = p.parse_args()
    print(json.dumps(assess(a.target, a.mtp), indent=2))
