"""Grade all marked rank/site decisions, historical arms, decoder seams and committed scores."""

import argparse
import json
from pathlib import Path
from assess_qwen38_packet_rollover import (
    bind,
    grade as previous,
    read,
    check,
    checksum,
    partition,
)
from assess_qwen38_position16_family_joint import bind_p15_slots, committed, wire_panel
from assess_qwen38_position16_family_capture import GDN, private
from stage_qwen38_committed_packet_joint import add_successor_contract, build_contract
from assess_qwen38_committed_packet_capture import PACKET, bind_candidate


def verify_manifest(root, manifest):
    mf = root / "target/inputs.sha256"
    check(checksum(mf) == manifest, "manifest")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        check(checksum(Path(p)) == h, "changed source")


def grade(root, verifier, native, manifest, reference=None, capture_manifest=None,
          successor_capture=None, successor_native=None, successor_manifest=None,
          successor_reference=None):
    base = root.parent / "ie026-q38-packet1720-target-Kp7s3WmL"
    previous(base, "control")
    refs = build_contract(verifier, json.loads(native.read_bytes()), reference, capture_manifest)
    refs = add_successor_contract(
        refs, successor_capture, successor_native, successor_manifest, reference, successor_reference
    )
    positions = sorted(refs)
    span = (positions[0], positions[-1])
    verify = (
        previous(root.parent / "ie026-q38-packet1720-mtp-G8kx27VZ", "mtp")
        if reference is None
        else bind_candidate(reference)
    )
    if successor_reference is not None:
        successor = bind_candidate(successor_reference)
        for rank in (0, 1):
            for position in (16, *PACKET):
                check(
                    verify[rank][0][position] == successor[rank][0][position],
                    "successor verifier changed a frozen committed row",
                )
        verify = successor
    verify_manifest(root, manifest)
    cap = root / "capture/control"
    old = base / "capture/control"
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "terminal and restored",
    )
    a, b = read(root / "control.json"), read(base / "control.json")
    check(
        len(a) == len(b) == 16
        and a[:7] + a[9:] == b[:7] + b[9:]
        and a[7] == a[8]
        and a[7]["arm"] == "apply"
        and a[7]["exact"],
        "frozen wires/repeats",
    )
    for ext, extra in (
        ("*.pt", set()),
        ("*.jsonl", {f"correction-band-rank{r}.jsonl" for r in (0, 1)}),
    ):
        check(
            {p.name for p in cap.glob(ext)} == {p.name for p in old.glob(ext)} | extra,
            "inventory",
        )
    for p in old.glob("*.pt"):
        private(cap / p.name, 8 * 1024**2 + 65536)
        check(checksum(cap / p.name) == checksum(p), "prior raw changed")
    report = []
    for r in (0, 1):

        def get(path, name):
            return read(path / f"{name}{r}.jsonl")

        for name in (
            "layer1-rank",
            "layer4-rank",
            "position16-rank",
            "correction16-rank",
        ):
            check(get(cap, name) == get(old, name), "frozen prefix " + name)
        for typ in ("gdn0-rank", "layers-rank", "rank"):
            a, b = partition(get(cap, typ)), partition(get(old, typ))
            if typ == "gdn0-rank":
                for idx in (0, 1):
                    bind_p15_slots(a[6 + idx], cap, r, idx)
                    bind_p15_slots(b[6 + idx], old, r, idx)
            check(
                len(a) == len(b) == 14
                and a[:6] + a[8:] == b[:6] + b[8:]
                and a[6] == a[7],
                "historical controls " + typ,
            )

            def prefix(g):
                return [
                    x
                    for x in g
                    if max(
                        [v["position"] for v in x["rows"]]
                        if typ == "rank"
                        else x["positions"]
                    )
                    <= 16
                ]

            check(
                prefix(a[6]) == prefix(b[6]) and len(prefix(a[6])) >= 3,
                "candidate prefix",
            )
        # 'rank' is the last transcript above.
        wire_source = successor_capture if successor_reference is not None else verifier
        refwire = partition(read(wire_source / "capture/mtp" / f"rank{r}.jsonl"))[0]
        wire = wire_panel(a[6], refwire)
        check(all(p >= 17 for p in wire["first_mismatch"].values()), "prefix changed")
        rr = get(cap, "rollover-rank")
        oldrr = get(old, "rollover-rank")
        check(len(rr) == len(oldrr) + 2 * (span[1] - PACKET[-1])
              and len(rr) % 2 == 0, "repeat geometry")
        decisions = get(cap, "correction-band-rank")
        check([x["position"] for x in decisions] == positions * 2, "wrong band")
        summaries = []
        for idx in (0, 1):
            slices = rr[idx * (len(rr) // 2) : (idx + 1) * (len(rr) // 2)]
            live, _, trans = bind(slices, a[6 + idx], r, "control", span)
            check(all(x["matched_state"] for x in trans), "serial state continuity")
            bypos = {f["packet"][0]: f for f in slices}
            check(bypos[16] == oldrr[idx * (len(rr) // 2)], "prior rollover frame")
            width = len(positions)
            for d in decisions[width * idx : width * (idx + 1)]:
                p = d["position"]
                st = d["states"].copy()
                order = st.pop("segment_admission")
                conv = st.pop("family_pos16")
                check(
                    d["rank"] == r
                    and list(order) == list(map(str, GDN))
                    and set(order) == set(conv),
                    "ordered descriptors",
                )
                for l in GDN:
                    k = str(l)
                    cr, rec = refs[p][k][r]["conv"], refs[p][k][r]["rec"]
                    receipt = order[k]
                    check(
                        receipt
                        == dict(
                            rank=r,
                            admitted=True,
                            mismatch=[],
                            blocked_by=None,
                            conv={
                                key: cr[key] for key in ("history", "current", "weight")
                            },
                            rec={
                                key: rec[key]
                                for key in ("entry_state", "a", "b", "A_log", "dt_bias")
                            },
                        ),
                        "admission",
                    )
                    check(
                        conv[k]
                        == dict(
                            rank=r,
                            applied=True,
                            target_inputs_exact=True,
                            verifier_inputs_exact=True,
                            output=cr["verifier_output"],
                            next_state=cr["serial_next"],
                        ),
                        "conv update",
                    )
                    check(
                        st.pop(f"position16_recurrent_layer{l}")
                        == dict(
                            rank=r,
                            joint=True,
                            entry=rec["entry_state"],
                            next=rec["next_state"],
                            output=rec["output"],
                        ),
                        "recurrence",
                    )
                    slot = get(cap, "correction16-rank")[idx]["states"][
                        f"layer{l}_joint_recurrent"
                    ]["slot"]
                    check(
                        type(slot) is int
                        and slot > 0
                        and (l != 0 or [slot] == bypos[p]["state"]["pre"]["slots"]),
                        "prior authenticated site owner",
                    )
                    check(
                        st.pop(f"layer{l}_joint_recurrent")
                        == dict(
                            slot=slot,
                            packed=cr["verifier_output"],
                            a=rec["a"],
                            b=rec["b"],
                            entry_state=rec["entry_state"],
                            next_state=rec["next_state"],
                            native_output=rec["output"],
                        ),
                        "actual slot and carried state",
                    )
                check(not st, "unknown state mutation")
            rows = {}
            for p in sorted(set(live) & set(verify[r][0]) - {16}):
                x, y = live[p], verify[r][0][p]
                check(x["wire"]["token"] == y["wire"]["token"], "token history")
                rows[p] = dict(
                    first_unequal_layer=next(
                        (l for l in range(64) if x["layers"][l] != y["layers"][l]), None
                    ),
                    layer_zero_entry=x["entry"] == y["entry"],
                    layer_zero_next=x["next"] == y["next"],
                    wire={
                        field: x["wire"][field] == y["wire"][field]
                        for field in ("hidden_sha256", "logits_sha256", "top_ids", "top_scores")
                    },
                )
            summaries.append(rows)
        check(summaries[0] == summaries[1], "repeated downstream evidence")
        report.append(
            dict(rank=r, rows=summaries[0], committed=wire, sites_per_position=len(GDN))
        )
    return report


def inspect_rejection(root, manifest, reference):
    """Localize a rejected row while keeping the full live gate failed."""
    check(reference is not None, "need a sealed verifier for rejection comparison")
    verify_manifest(root, manifest)
    baseline = root.parent / "ie026-q38-packet1720-target-Kp7s3WmL"
    wires = read(root / "control.json")
    check(wires[:7] == read(baseline / "control.json")[:7], "frozen leading wire controls")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check(
        (root / "exit-status.txt").read_text().strip() == "1"
        and not (root / "watchdog-stop").exists()
        and stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
        "diagnostic failure or endpoint restoration",
    )
    verifier = bind_candidate(reference)
    report = []
    for rank in (0, 1):
        path = root / f"capture/control/rejected-band-rank{rank}.json"
        private(path, 192 * 1024)
        row = json.loads(path.read_bytes())
        position, layer = row["position"], row["layer"]
        completed = row["completed_layers"]
        check(row["rank"] == rank and position in range(PACKET[0], PACKET[-1] + 5) and layer in GDN
              and set(completed) == {str(i) for i in range(layer)}, "rejection binding")
        observed = verifier[rank][0]
        layers = observed[position]["layers"] if position in observed else None
        first = None if layers is None else next(
            (i for i in range(layer) if [v[0] for v in completed[str(i)]] != layers[i]), None
        )
        (reference_arm,) = partition(read(reference / f"capture/mtp/rank{rank}.jsonl"))
        reference_wire = committed(reference_arm)
        completed_positions = {}
        if position > PACKET[0]:
            cap = root / "capture/control"
            admitted = read(cap / f"correction-band-rank{rank}.jsonl")
            check([r["position"] for r in admitted] == list(range(PACKET[0], position))
                  and all(r["request"] == row["request"] for r in admitted),
                  "completed steps lack marked request custody")
            arm = partition(read(cap / f"rank{rank}.jsonl"))[-1]
            serial_frames = {f["packet"][0]: f for f in read(cap / f"rollover-rank{rank}.jsonl")}
            for decision in admitted:
                p = decision["position"]
                frame = serial_frames[p]
                check(frame["packet"] == [p] and set(frame["layers"]) == set(map(str, range(64))),
                      "incomplete decoder boundary")
                check(len(decision["states"]["segment_admission"]) == len(GDN)
                      and all(v["admitted"] for v in decision["states"]["segment_admission"].values()),
                      "incomplete GDN operand admission")
                serial, = (w for event in arm for w in event["rows"] if w["position"] == p)
                expected = reference_wire[p]
                completed_positions[p] = dict(
                    exact_decoder_layers=None if p not in observed else sum(
                        [v[0] for v in frame["layers"][str(l)]] == observed[p]["layers"][l]
                        for l in range(64)
                    ),
                    wire={k: serial[k] == expected[k] for k in (
                        "token", "hidden_sha256", "logits_sha256", "top_ids", "top_scores"
                    )},
                )
        report.append(dict(rank=rank, position=position, rejected_at_layer=layer,
                           mismatched_operands=row["mismatch"], first_unequal_layer=first,
                           verifier_decoder_observed=layers is not None,
                           committed_before_rejection=completed_positions))
    return dict(status="rejected", ranks=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "verifier", "native"):
        p.add_argument(k, type=Path)
    p.add_argument("manifest")
    p.add_argument("--reference", type=Path)
    p.add_argument("--capture-manifest")
    p.add_argument("--successor-capture", type=Path)
    p.add_argument("--successor-native", type=Path)
    p.add_argument("--successor-manifest")
    p.add_argument("--successor-reference", type=Path)
    p.add_argument("--inspect-rejection", action="store_true")
    args = vars(p.parse_args())
    inspect = args.pop("inspect_rejection")
    if inspect:
        result = inspect_rejection(args["root"], args["manifest"], args["reference"])
    else:
        result = grade(**args)
    print(json.dumps(result, indent=2))
