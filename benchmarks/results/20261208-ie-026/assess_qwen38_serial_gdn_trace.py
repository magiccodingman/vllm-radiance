"""Locate the first raw difference for naturally generated serial GDN pairs."""

import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_natural_oracle import first_difference, read
from assess_qwen38_native_verifier import load_steps


def compare_rank(root, rank, shared, split):
    arms = [load_steps(root, mode, rank) for mode in ("control", "mtp")]
    count = min(shared + 1, *(len(steps) for steps in arms))
    if any(any(len(step["rows"]) != 1 for step in steps[:count])
           for steps in arms):
        raise ValueError("missing single-row serial trace")
    left, right = ([step["rows"][0] for step in steps[:count]] for steps in arms)
    for rows in (left, right):
        start = rows[0]["position"]
        if [row["position"] for row in rows] != list(range(start, start + count)):
            raise ValueError("noncontiguous logical positions")
    if any((a["position"], a["token"]) != (b["position"], b["token"])
           for a, b in zip(left, right, strict=True)):
        raise ValueError("raw comparison does not share token history")
    if split is not None and split < count and left[split]["top_ids"][0] == right[split]["top_ids"][0]:
        raise ValueError("raw top token did not reproduce the wire divergence")
    return {"rank": rank, "init_position": left[0]["position"],
            "rows_for_common_history": count,
            "covers_full_common_history": count == shared + 1,
            "covers_wire_split": split is not None and split < count,
            "first_hidden_difference": first_difference(
                [r["hidden_sha256"] for r in left], [r["hidden_sha256"] for r in right]),
            "first_logit_difference": first_difference(
                [r["logits_sha256"] for r in left], [r["logits_sha256"] for r in right]),
            "first_top_token_difference": first_difference(
                [r["top_ids"][0] for r in left], [r["top_ids"][0] for r in right])}


def decoder_boundary(root, frozen, rank, summary):
    modes = ("control", "mtp")
    for mode in modes:
        if load_steps(root, mode, rank) != load_steps(frozen, mode, rank):
            raise ValueError(f"{mode} rank {rank}: raw trace changed under decoder observer")
    step = summary["first_hidden_difference"]
    if step is None or not 0 <= step < 4:
        raise ValueError("first hidden difference is outside the bounded decoder observer")
    position = summary["init_position"] + step
    left, right = (normalized_frame(read_frames(root, mode, rank)[step], position)
                   for mode in modes)
    if any(list(frame["layers"]) != list(range(64)) for frame in (left, right)):
        raise ValueError("unexpected decoder layer inventory")
    differences = [layer for layer in left["layers"] if left["layers"][layer] != right["layers"][layer]]
    return {"context_position": position, "embedding_exact": left["embedding"] == right["embedding"],
            "first_unequal_layer": next(iter(differences), None), "unequal_layers": len(differences)}



def focal_stages(root, rank, boundary):
    receipts = [read(root / "capture" / mode / f"serial-gdn-stages-rank{rank}.json")
                for mode in ("control", "mtp")]
    position = boundary["context_position"]
    if boundary["first_unequal_layer"] != 0 or any(
        (frame["rank"], frame["step"], frame["position"]) != (rank, 1, position)
        for frame in receipts
    ):
        raise ValueError("GDN focal row does not bind to the first unequal decoder boundary")
    order = ("input", "gates", "conv_entry", "recurrent_entry",
             "conv_output", "core", "conv_exit", "recurrent_exit")
    left, right = (frame["stages"] for frame in receipts)
    if any(set(frame) != set(order) for frame in (left, right)):
        raise ValueError("missing serial GDN stage fingerprint")
    return {key: left[key] == right[key] for key in order}



def grade(root, *, frozen=None, include_gdn_stages=False):
    if include_gdn_stages and frozen is None:
        raise ValueError("stage attribution requires the frozen decoder trace")
    if (root / "exit-status.txt").read_text().strip() != "0" or (root / "watchdog-stop").exists():
        raise ValueError("guarded comparison did not pass")
    restored = read(root / "restored-stream.json")
    if not restored["done"] or restored["finish_events"] != 1 or restored["content_chunks"] <= 0:
        raise ValueError("missing restored endpoint evidence")
    traces = []
    for mode in ("control", "mtp"):
        check = read(root / f"{mode}.comparison.json")
        if not all(check[key] for key in ("unmarked_repeats_exact", "unmarked_matches_archive",
                                         "marked_matches_unmarked")):
            raise ValueError(f"{mode}: wire fidelity failed")
        wire = read(root / f"{mode}.json")
        if not wire["frozen_wire"] or any(wire["metric_delta"].values()):
            raise ValueError(f"{mode}: expected a frozen non-speculative response")
        traces.append(read(root / f"{mode}.private.json")["marked"])
    ids = [t["ids"] for t in traces]
    split = first_difference(*ids)
    # The last common generated token is an input to scoring the divergent row.
    shared = len(ids[0]) - 1 if split is None else split
    ranks = [compare_rank(root, rank, shared, split) for rank in (0, 1)]
    if frozen is not None:
        for item in ranks:
            boundary = decoder_boundary(root, frozen, item["rank"], item)
            item["decoder_boundary"] = boundary
            if include_gdn_stages:
                for mode in ("control", "mtp"):
                    if read_frames(root, mode, item["rank"]) != read_frames(frozen, mode, item["rank"]):
                        raise ValueError("focal observer changed the decoder layer trace")
                item["gdn_stage_exact"] = focal_stages(root, item["rank"], boundary)
    return {"run": root.name, "first_wire_token_difference": split,
            "common_history_ranks": ranks, "restoration": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--include-gdn-stages", action="store_true")
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
