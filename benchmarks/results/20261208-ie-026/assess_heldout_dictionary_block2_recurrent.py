"""Compare live recurrent entry reads with a sealed repaired verifier run."""

import argparse
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_block2_split_apply import assess as assess_predecessor
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read
from replay_qkvz_family import sha


FIELDS = {"q", "k", "v", "a", "b", "decay", "bias"}


def words(tensor):
    dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[tensor.dtype]
    return tensor.contiguous().view(dtype)


def assess(root, stock, checkpoint, frontier, split, repaired, *, plan=None, candidate=None, verified_frontier=None, allow_relocated=False):
    previous = assess_predecessor(root, stock, checkpoint, frontier, split)
    frozen = read(repaired)
    for rank, cases in previous["ranks"].items():
        for case, old in zip(cases, frozen["ranks"][str(rank)], strict=True):
            # The physical ordinals and state coordinates are recorded separately.
            fields = ("control_step", "rows", "slot", "differences_vs_solo",
                      "accepted_wire_exact_vs_solo", "target_logits_sha256")
            if candidate is not None:
                fields = ("control_step", "rows", "slot", "accepted_wire_exact_vs_solo")
            if any(case[key] != old[key] for key in fields):
                raise ValueError("recurrent capture changed a frozen numerical boundary or verifier result")
        if not all(case["frozen_native_state_exact"] for case in (cases[:2] if allow_relocated else cases)):
            raise ValueError("recurrent capture lost a frozen predecessor state")
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = []
    for step, slot, rows in placements:
        name = observer / f"dictionary-gdn2-recurrent-step-{step:03}"
        entry = read(name.with_suffix(".json"))
        conv_read = read(observer / f"dictionary-gdn2-history-step-{step:03}.json")
        payload = private_bytes(name.with_suffix(".pt"), 4 * 1024**2)
        data = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        if ((entry["step"], entry["slot"], entry["rows"]) != (step, slot, rows)
                or set(data) != FIELDS | {"state"}
                or entry["indices"] != conv_read["indices"]
                or entry["accepted"] != conv_read["window"] + 1
                or entry["selected"] != entry["indices"][entry["accepted"] - 1]
                or not 0 < entry["selected"] < entry["capacity"]
                or sha(data["state"]) != entry["state_sha256"]
                or {field: sha(data[field]) for field in FIELDS} != entry["operand_sha256"]):
            raise ValueError("unverified recurrent read coordinates or raw operands")
        packed = torch.cat([data[key].flatten(1) for key in ("q", "k", "v")], dim=1)
        for site, value in (("gdn.conv", packed), ("gdn.a", data["a"]), ("gdn.b", data["b"])):
            if [sha(row) for row in value] != fingerprint(observer, 0, step, slot, site):
                raise ValueError(f"recurrent operand does not match the independent {site} trace")
        if not bool(torch.isfinite(data["state"]).all()):
            raise ValueError("recurrent read contains nonfinite state")
        if not result:
            solo = data
        equal = {field: sha(solo[field]) == sha(data[field]) for field in sorted(FIELDS)}
        state_delta = (words(solo["state"]) != words(data["state"])).flatten(1)
        result.append(dict(
            receipt=entry, operands_exact_vs_solo=equal, state_dtype=str(data["state"].dtype),
            state_shape=list(data["state"].shape),
            state_words_different_by_head=state_delta.count_nonzero(dim=1).tolist(),
            state_max_abs_delta=float((solo["state"].double() - data["state"].double()).abs().max()),
        ))
    def consumed_history(step):
        name = observer / f"dictionary-gdn2-history-step-{step:03}"
        entry = read(name.with_suffix(".json"))
        payload = private_bytes(name.with_suffix(".raw"), 4096 * 6 * 2, size=4096 * 6 * 2)
        full = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(4096, 6)
        window = entry["window"]
        history = full[:, window:window + 3]
        if sha(history) != entry["history_sha256"]:
            raise ValueError("consumed convolution history failed authentication")
        return history

    left, right = [consumed_history(step) for step, _, _ in placements[:2]]
    q_heads, head_width = solo["q"].shape[1:]
    value_heads = solo["v"].shape[1]
    if value_heads % q_heads or solo["k"].shape[1:] != solo["q"].shape[1:]:
        raise ValueError("unexpected grouped query/key head geometry")
    width = q_heads * head_width
    head_map = []
    for channel, offset in torch.nonzero(words(left) != words(right)).tolist():
        projection = "q" if channel < width else "k" if channel < 2 * width else "v"
        projection_index = ("q", "k", "v").index(projection)
        head = (channel - projection_index * width) // head_width
        head_map.append(dict(channel=channel, history_offset=offset, projection=projection, head=head,
                             associated_state_heads=[h for h in range(value_heads)
                                                     if (h if projection == "v" else h // (value_heads // q_heads)) == head]))
    if plan is not None:
        heads = [i for i, count in enumerate(result[1]["state_words_different_by_head"]) if count]
        if heads != [8, 9] or any(
            result[index]["receipt"]["state_sha256"] != result[1]["receipt"]["state_sha256"]
            or not all(result[index]["operands_exact_vs_solo"].values()) for index in (1, 2)
        ):
            raise ValueError("recurrent repair plan requires the exact repeated two-head witness")
        raw = solo["state"][heads].contiguous().view(torch.uint8).numpy().tobytes()
        manifest = dict(
            heads=heads, accepted=result[0]["receipt"]["accepted"],
            solo_state=result[0]["receipt"]["state_sha256"],
            mixed_state=result[1]["receipt"]["state_sha256"],
            operands=result[0]["receipt"]["operand_sha256"],
            head_sha256=sha(solo["state"][heads]),
            stock_recurrent_by_step={
                str(role["control_step"]): fingerprint(observer, 0, step, slot, "gdn.recurrent")
                for role, (step, slot, _) in zip(assessed_placements(observer)[1], placements, strict=True)
            },
        )
        for name, data in (("recurrent-reference.json", json.dumps(manifest, sort_keys=True).encode()),
                           ("recurrent-rank0-heads.raw", raw)):
            with open(plan / name, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                stream.write(data)
    report = dict(recurrent_reads=result, history_word_head_map=head_map, predecessor=previous,
                  restored_stream=previous["restored_stream"])
    if candidate is not None:
        before = read(candidate)
        frozen_reads = before["recurrent_reads"]
        if allow_relocated:
            strip = lambda frame: {**frame, "receipt": {
                key: value for key, value in frame["receipt"].items() if key not in {"step", "indices", "selected"}
            }}
            exact_reads = result[:2] == frozen_reads[:2] and all(
                strip(now) == strip(old) for now, old in zip(result[2:], frozen_reads[2:], strict=True)
            )
        else:
            exact_reads = result == frozen_reads
        if not exact_reads or head_map != before["history_word_head_map"]:
            raise ValueError("recurrent intervention changed the sealed native read or current operands")
        solo = fingerprint(observer, 0, *placements[0][:2], "gdn.recurrent")
        controls = []
        for step, slot, rows in placements:
            effective = fingerprint(observer, 0, step, slot, "gdn.recurrent")
            path = observer / f"dictionary-gdn2-recurrent-apply-step-{step:03}.json"
            if rows == 8:
                expected = dict(step=step, slot=slot, heads=[8, 9], stock_shadow_exact=True,
                                native_write_exact=True, peer_exact=True, effective=effective)
                if read(path) != expected:
                    raise ValueError("recurrent shadow, native cache write or peer fidelity failed")
            elif path.exists():
                raise ValueError("recurrent intervention touched a solo control")
            controls.append(dict(step=step, slot=slot, rows=rows, recurrent_exact_vs_solo=effective == solo))
        report["recurrent_intervention"] = controls
    if verified_frontier is not None:
        verification = read(verified_frontier)
        if candidate is None or not verification["observer_off_positions_exact"]:
            raise ValueError("recurrent intervention requires an observer-off authenticated full frontier")
        for rank, cases in previous["ranks"].items():
            for case, full in zip(cases[1:], verification["verifier"][str(rank)], strict=True):
                raw_exact = case["target_logits_sha256"] == cases[0]["target_logits_sha256"]
                if (case["step"], case["accepted_wire_exact_vs_solo"], raw_exact) != (
                    full["step"], full["accepted_wire_exact"], full["raw_target_logits_exact"]
                ):
                    raise ValueError("recurrent full grader disagrees with the causal receipt")
        with verified_frontier.open("rb") as stream:
            report["full_frontier_sha256"] = file_digest(stream, "sha256").hexdigest()
        report["verifier"] = verification["verifier"]
        report["all_four_predecessor_controls_exact"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "stock", "checkpoint", "frontier", "split", "repaired"):
        parser.add_argument(arg, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", type=Path)
    modes.add_argument("--candidate", type=Path)
    parser.add_argument("--verified-frontier", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.checkpoint, args.frontier, args.split, args.repaired,
                            plan=args.plan, candidate=args.candidate,
                            verified_frontier=args.verified_frontier), indent=2))
