"""Reject unbound marked and passive captures before comparing second-row GDN boundaries."""

import argparse
import json
from pathlib import Path
from prepare_qwen38_position15_window import ROOTS
from assess_qwen38_attention_trace import focal_value


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def partition(events):
    groups = []
    for e in events:
        start = e["step"] == 0
        if start:
            groups.append([])
        if not groups:
            raise ValueError("missing fresh marked trace")
        groups[-1].append(e)
    return groups


def posview(row, pos):
    index = row["positions"].index(pos)
    return {
        name: [None if channel is None else channel[index] for channel in operands]
        for name, operands in row["rows"].items()
    }


def view_at(rows, pos):
    matches = [e for e in rows if pos in e["positions"]]
    if len(matches) != 1:
        raise ValueError("duplicate or absent observation at position")
    return matches[0]


def verify(root, mode):
    import hashlib

    run = ROOTS[mode][0]
    sha = {
        "mtp": "473e87be58a654f3e51114271284cf9615473b9628b3aa8d1abdbe5349ce01bf",
        "control": "e0b2996f36a91209b3b4d69f7ad669c228c22ae2fa813af9a9d5146f392048dc",
    }[mode]
    if (
        hashlib.sha256(
            (root / "target/ie026_native_layers.py").read_bytes()
        ).hexdigest()
        != sha
    ):
        raise ValueError("wrong installed observer revision")
    capture = root / "capture" / mode
    archive = root.parent / run / "capture" / mode
    wires = read(root / f"{mode}.json")
    if (
        (root / "exit-status.txt").read_text().strip() != "0"
        or len(wires) != 6
        or [r["arm"] for r in wires] != ["before", "off", "on", "on", "off", "after"]
        or not all(
            r["exact"] and r["mode"] == mode and r["sha256"] == r["expected"]
            for r in wires
        )
    ):
        raise ValueError("wire or restoration gate incomplete")
    result = []
    for rank in (0, 1):
        bundles = {}
        for name in ("rank", "gdn0-rank", "layers-rank"):
            filename = f"{name}{rank}.jsonl"
            old = read(archive / filename)
            new = partition(read(capture / filename))
            if len(new) != 4 or not all(
                x["rank"] == rank for group in new for x in group
            ):
                raise ValueError("four matched worker executions required")
            if name == "rank":
                if not all(group == old for group in new):
                    raise ValueError(
                        "complete native capture differs from frozen execution"
                    )
            else:
                if new[0] != old or new[3] != old or new[1] != new[2]:
                    raise ValueError(
                        "frozen off-arm or repeated on-arm history differs"
                    )
                for baseline in old:
                    step = baseline["step"]
                    records = [x for x in new[1] if x["step"] == step]
                    if len(records) != 1:
                        raise ValueError("missing covered step")
                    ob = records[0]
                    for p in baseline["positions"]:
                        if name == "layers-rank":
                            ia = ob["positions"].index(p)
                            ib = baseline["positions"].index(p)
                            if (
                                ob["embedding"][ia] != baseline["embedding"][ib]
                                or ob["layers"].keys() != baseline["layers"].keys()
                                or any(
                                    focal_value(ob["layers"][k], ia)
                                    != focal_value(baseline["layers"][k], ib)
                                    for k in ob["layers"]
                                )
                            ):
                                raise ValueError("prior decoder observation changed")
                        elif (
                            posview(ob, p) != posview(baseline, p)
                            or ob["states"] != baseline["states"]
                        ):
                            raise ValueError(
                                "prior GDN state or verifier intervention changed"
                            )
            bundles[name] = new[1]
        g, l = (view_at(bundles[k], 15) for k in ("gdn0-rank", "layers-rank"))
        expected = [15] if mode == "control" else [14, 15]
        if (
            g["positions"] != expected
            or l["positions"] != expected
            or g["step"] != l["step"]
            or g["step"] != (2 if mode == "control" else 1)
        ):
            raise ValueError("unmatched source, row or native step")
        if mode == "mtp" and set(g["states"].get("batched_paged_verifier", {})) != {
            str(i) for i in range(3, 64, 4)
        }:
            raise ValueError("frozen position-14 intervention missing")
        i = l["positions"].index(15)
        result.append(
            dict(
                gdn=posview(g, 15),
                embedding=l["embedding"][i],
                decoder=[focal_value(l["layers"][str(k)], i) for k in range(64)],
            )
        )
    return result


def assess(control, candidate):
    output = []
    for r, (left, right) in enumerate(
        zip(verify(control, "control"), verify(candidate, "mtp"), strict=True)
    ):
        if left["embedding"] != right["embedding"]:
            raise ValueError("input embedding mismatch")
        output.append(
            dict(
                rank=r,
                layer0_gdn_equal={
                    k: left["gdn"][k] == right["gdn"][k]
                    for k in sorted(left["gdn"].keys() & right["gdn"].keys())
                },
                unequal_decoder_layers=[
                    i for i in range(64) if left["decoder"][i] != right["decoder"][i]
                ],
            )
        )
    return dict(
        target=control.name, candidate=candidate.name, position=15, ranks=output
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("mtp", type=Path)
    a = p.parse_args()
    print(json.dumps(assess(a.control, a.mtp), indent=2))
