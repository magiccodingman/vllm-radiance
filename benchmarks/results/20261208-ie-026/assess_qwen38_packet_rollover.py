"""Compare only committed matching-history rows, retaining provisional duplicates and rollover custody."""

import argparse, json, re
from pathlib import Path
from assess_qwen38_position15 import check, read, partition
from assess_qwen38_attention_trace import focal_value
from prepare_qwen38_position15_window import checksum
from stage_qwen38_packet_rollover import BASE

MANIFEST = {
    "control": "cae2c85dbf0f5209e820901ccc7b42cfe4bfe213f1282adf69375e969edbbc2e",
    "mtp": "a5cd3a86feed3663b722906294995c5f338ca9375010229c8366617d8e08999c",
}
SPAN = (17, 20)


def observer_span(root):
    boundary = root.resolve() / "target/ie026_gdn_boundary.py"
    manifest = (boundary.parent / "inputs.sha256").read_text().splitlines()
    check(f"{checksum(boundary)}  {boundary}" in manifest, "unsealed rollover observer")
    spans = re.findall(r"^ROLL_WINDOW = \(17, (20|22|23)\)$", boundary.read_text(), re.MULTILINE)
    check(len(spans) == 1, "unregistered rollover observation window")
    return 17, int(spans[0])


def project(frame, ordinal):
    pos = frame["packet"][frame["indices"][ordinal]]
    idx = frame["indices"][ordinal]
    pre, post = frame["state"]["pre"], frame["state"]["post"]
    return dict(
        pos=pos,
        packet=frame["packet"],
        offset=idx,
        accepted=pre["accepted"],
        entry=pre["digests"][pre["read_column"]]
        if idx == 0
        else post["digests"][idx - 1],
        next=post["digests"][idx],
        conv=dict(
            weight=frame["conv"]["weight"],
            current=frame["conv"]["current"][ordinal],
            history=frame["conv"]["history"][ordinal],
        ),
        embedding=focal_value(frame["embedding"], ordinal),
        layers=[focal_value(frame["layers"][str(l)], ordinal) for l in range(64)],
        rows={
            k: [None if val is None else val[ordinal] for val in cols]
            for k, cols in frame["rows"].items()
        },
    )


def bind(roll, events, rank, role, span=SPAN):
    lo, hi = span
    expected = []
    for step, evt in enumerate(events):
        packet = [w["position"] for w in evt["rows"]]
        ids = [i for i, p in enumerate(packet) if lo - 1 <= p <= hi + 1]
        if ids:
            expected.append((step, packet, ids))
    check(len(roll) == len(expected) > 1, "focal event inventory")
    committed = {}
    occurrences = []
    steps = []
    for f, (step, packet, indices) in zip(roll, expected, strict=True):
        n = 1 if role == "control" else 4
        check(
            (f["role"], f["rank"], f["packet"], f["indices"])
            == (role, rank, packet, indices)
            and len(packet) == n
            and len(f["layers"]) == 64,
            "real scheduled rows",
        )
        pre, post = f["state"]["pre"], f["state"]["post"]
        check(
            all(
                pre[k] == post[k]
                for k in (
                    "slots",
                    "accepted",
                    "cu",
                    "read_slot",
                    "read_column",
                    "conv_slot",
                )
            ),
            "slot mapping moved during packet",
        )
        slots = pre["slots"]
        accepted = pre["accepted"]
        check(
            len(slots) == len(set(slots)) == n
            and min(slots) > 0
            and 1 <= accepted <= n
            and pre["cu"] == [0, n]
            and pre["read_column"] == accepted - 1
            and pre["read_slot"] == slots[accepted - 1]
            and pre["conv_slot"] == slots[0]
            and (f["conv"]["slot"], f["conv"]["accepted"]) == (slots[0], accepted),
            "native slot selection",
        )
        check(
            len(pre["digests"]) == len(post["digests"]) == n
            and all(
                len(v) == len(indices)
                for v in [f["conv"]["current"], f["conv"]["history"]]
            ),
            "observed extent",
        )
        check(step + 1 < len(events), "successor boundary unavailable")
        boundary = events[step + 1]["rows"][0]["position"]
        steps.append(
            dict(
                step=step,
                packet=packet,
                accepted=accepted,
                next_start=boundary,
                slots=slots,
                read_column=pre["read_column"],
                entry=pre["digests"][accepted - 1],
                post_state=post["digests"],
            )
        )
        for group_i, offset in enumerate(indices):
            q = project(f, group_i)
            w = events[step]["rows"][offset]
            q["wire"] = w
            q["committed"] = q["pos"] < boundary
            q["step"] = step
            occurrences.append(q)
            if q["committed"]:
                check(q["pos"] not in committed, "ambiguous committed row")
                committed[q["pos"]] = q
    check(
        all(p in committed for p in range(lo - 1, hi + 2)), "incomplete committed span"
    )
    transitions = []
    for a, b in zip(steps, steps[1:]):
        check(a["next_start"] == b["packet"][0], "nonadjacent rollover")
        consumed = b["packet"][0] - a["packet"][0]
        check(0 < consumed <= len(a["packet"]), "unexpected verified advancement")
        prior = a["post_state"][consumed - 1]
        transitions.append(
            dict(
                previous_step=a["step"],
                next_step=b["step"],
                from_pos=b["packet"][0] - 1,
                to_pos=b["packet"][0],
                prior_write_slot=a["slots"][consumed - 1],
                actual_read_slot=b["slots"][b["read_column"]],
                accepted=b["accepted"],
                matched_state=prior == b["entry"],
            )
        )
    return committed, occurrences, transitions


def grade(root, role):
    from assess_qwen38_position16_family_capture import private

    root = root.resolve()
    old = root.parent / BASE[role][0]
    cap = root / "capture" / role
    peer = old / "capture" / role
    mf = root / "target/inputs.sha256"
    check(checksum(mf) == MANIFEST[role], "sealed source")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        check(checksum(Path(p)) == h, "source drift")
    stream = json.loads((root / "restored-stream.json").read_text())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "restoration",
    )
    check(
        read(root / f"{role}.json") == read(old / f"{role}.json"),
        "all original wire arms",
    )
    check(
        {p.name for p in cap.glob("*.jsonl")}
        == {p.name for p in peer.glob("*.jsonl")}
        | {f"rollover-rank{r}.jsonl" for r in (0, 1)},
        "side transcript inventory",
    )
    for p in peer.glob("*.jsonl"):
        check(read(cap / p.name) == read(p), "frozen numerical transcript " + p.name)
    out = []
    for rank in (0, 1):
        path = cap / f"rollover-rank{rank}.jsonl"
        private(path, 2 * 1024**2)
        rr = read(path)
        groups = partition(read(cap / f"rank{rank}.jsonl"))
        arms = (groups[6], groups[7]) if role == "control" else (groups[0],)
        check(len(rr) % len(arms) == 0, "repeat count")
        size = len(rr) // len(arms)
        bound = [
            bind(rr[i * size : (i + 1) * size], ev, rank, role)
            for i, ev in enumerate(arms)
        ]
        # Numerical rows are independent of physical slot numbers. Each mapping is authenticated above.
        check(all(x[:2] == bound[0][:2] for x in bound), "repeat numerical data")
        out.append(bound[0])
    return out


def compare(target, mtp):
    out = []
    for rank, ((left, _, ls), (right, occ, rs)) in enumerate(
        zip(grade(target, "control"), grade(mtp, "mtp"), strict=True)
    ):
        aligned = {}
        for pos in range(SPAN[0] - 1, SPAN[1] + 2):
            x, y = left[pos], right[pos]
            wx, wy = x["wire"], y["wire"]
            check(
                wx["token"] == wy["token"],
                "committed input history changed within bounded span",
            )
            neq = [
                i
                for i, (a, b) in enumerate(zip(x["layers"], y["layers"], strict=True))
                if a != b
            ]
            aligned[pos] = dict(
                mtp_step=y["step"],
                mtp_offset=y["offset"],
                entry=x["entry"] == y["entry"],
                next=x["next"] == y["next"],
                conv={k: x["conv"][k] == y["conv"][k] for k in x["conv"]},
                operations={
                    k: x["rows"][k] == y["rows"][k]
                    for k in (
                        "input",
                        "qkvz",
                        "ba",
                        "convolution_split",
                        "core",
                        "norm",
                        "output",
                    )
                },
                embedding=x["embedding"] == y["embedding"],
                first_decoder_difference=neq[0] if neq else None,
                wire={
                    k: wx[k] == wy[k]
                    for k in ("hidden_sha256", "logits_sha256", "top_ids", "top_scores")
                },
            )
        repeated = [v for v in occ if v["pos"] == 17]
        out.append(
            dict(
                rank=rank,
                aligned=aligned,
                target_rollover=ls,
                verifier_rollover=rs,
                position17_occurrences=[
                    dict(
                        step=v["step"],
                        packet=v["packet"],
                        offset=v["offset"],
                        committed=v["committed"],
                        entry_state=v["entry"],
                        logical_history=v["conv"]["history"],
                        logits=v["wire"]["logits_sha256"],
                    )
                    for v in repeated
                ],
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("mtp", nargs="?", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(a.target, a.mtp)
            if a.mtp
            else [
                {"rank": i, "checked": list(v[0])}
                for i, v in enumerate(grade(a.target, "control"))
            ],
            indent=2,
        )
    )
