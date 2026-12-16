"""Grade QSA V-only substitution and the resolved FP8 attention cache reads."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_block2_recurrent import assess as assess_recurrent
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from replay_qkvz_family import differing, sha
from replay_qsa3_qkv import checkpoint_qkv


def attention(frame, dtype):
    key = frame["key"].view(dtype).double().transpose(0, 1)
    value = frame["value"].view(dtype).double().transpose(0, 1)
    heads, width = frame["query"].shape
    kv_heads = key.shape[0]
    if heads % kv_heads or not all(bool(torch.isfinite(t).all()) for t in (key, value)):
        raise ValueError("invalid selected FP8 attention head groups or data")
    query = frame["query"].double().reshape(kv_heads, heads // kv_heads, width)
    probability = torch.softmax((query @ key.transpose(-2, -1)) * width**-0.5, dim=-1)
    return (probability @ value).reshape(heads, width).to(torch.bfloat16)


def read_cache(observer, rank, step, slot, rows):
    name = observer / f"dictionary-qsa3-cache-rank-{rank}-step-{step:03}"
    receipt = read(name.with_suffix(".json"))
    dtype = {"torch.float8_e4m3fn": torch.float8_e4m3fn,
             "torch.float8_e4m3fnuz": torch.float8_e4m3fnuz}[receipt["dtype"]]
    frames = torch.load(BytesIO(private_bytes(name.with_suffix(".pt"), 1024 * 1024)),
                        weights_only=True, map_location="cpu")
    if (receipt["rank"], receipt["step"], receipt["slot"], receipt["rows"], len(frames)) != (rank, step, slot, rows, 4):
        raise ValueError("QSA cache receipt does not match the sealed placement")
    queries = [sha(frame["query"]) for frame in frames]
    outputs = [sha(frame["stock"]) for frame in frames]
    if (queries != fingerprint(observer, rank, step, slot, "qsa.main-query")
            or outputs != fingerprint(observer, rank, step, slot, "qsa.attention-result")):
        raise ValueError("QSA cache frame changed independent query or output")
    packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
    start, stop = packet["query_starts"][slot:slot + 2]
    positions = packet["positions"][start:stop]
    if positions != [46, 47, 48, 49]:
        raise ValueError("QSA cache receipt lost the authenticated verifier positions")
    for offset, (position, row, frame) in enumerate(zip(positions, receipt["selected"], frames, strict=True)):
        selected = row["logical"]
        scheduler_offset = packet["computed_tokens_host"][slot] + offset
        # The first capture stored the scheduler offset in the position field.
        position_valid = (row["position"] == scheduler_offset if "scheduler_computed_offset" not in row
                          else row["position"] == position and row["scheduler_computed_offset"] == scheduler_offset)
        if (not position_valid or row["owner"] != slot or not 0 < len(selected) <= 64
                or not all(0 <= i <= position for i in selected) or len(set(selected)) != len(selected)
                or len(row["physical_pages"]) != len(selected)
                or any(p < 0 for p in row["physical_pages"])
                or set(frame) != {"query", "stock", "key", "value"}
                or {key: sha(value) for key, value in frame.items()} != row["hashes"]
                or frame["key"].shape != frame["value"].shape
                or frame["key"].shape[0] != len(selected)):
            raise ValueError("QSA cache raw bytes do not match selected-token receipt")
    return receipt, dtype, frames


def assess(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline, verified):
    previous = assess_recurrent(root, stock, checkpoint, frontier, split, repaired,
                                candidate=recurrent_capture, verified_frontier=verified)
    old = read(baseline)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = {}
    for rank in (0, 1):
        weight = checkpoint_qkv(checkpoint, rank, layer=3)
        qkv = old["ranks"][str(rank)]["projections"]["qkv"]
        cases = []
        captures = [read_cache(observer, rank, *layout) for layout in placements]
        solo_meta, dtype, solo_frames = captures[0]
        for index, ((step, slot, rows), (meta, live_dtype, frames)) in enumerate(zip(placements, captures, strict=True)):
            if live_dtype != dtype:
                raise ValueError("QSA FP8 format changed")
            _, raw = capture(observer, rank, step, slot, rows, sha(weight), family="block3", kind="qkv")
            prior = qkv["comparisons"][index]
            if sha(raw["input"]) != prior["input_sha256"] or sha(raw["stock"]) != prior["stock_sha256"]:
                raise ValueError("QSA V trial changed the frozen stock projection")
            apply = observer / f"dictionary-qsa3-v-apply-step-{step:03}.json"
            effective = fingerprint(observer, rank, step, slot, "qsa.effective-qkv")
            solo_effective = fingerprint(observer, rank, *placements[0][:2], "qsa.effective-qkv")
            if effective != solo_effective:
                raise ValueError("effective QKV differs from solo after V-only substitution")
            if rank == 1 and rows == 8:
                row = read(apply)
                if (row["step"], row["slot"], row["position"], row["exact_sha256"], row["peers_exact"]) != (
                    step, slot, 48, qkv["solo_reference_sha256"], True
                ):
                    raise ValueError("mixed rank-one V substitution lost its receipt")
            elif rank == 1 and apply.exists():
                raise ValueError("V substitution touched a solo control")
            details = []
            for position, (solo_row, row, a, b) in enumerate(
                zip(solo_meta["selected"], meta["selected"], solo_frames, frames, strict=True), 46
            ):
                seq_a, seq_b = solo_row["logical"], row["logical"]
                one, two = {x: i for i, x in enumerate(seq_a)}, {x: i for i, x in enumerate(seq_b)}
                common = sorted(one.keys() & two.keys())
                ref_a, ref_b = attention(a, dtype), attention(b, dtype)
                details.append(dict(
                    position=position, selected_count=len(seq_b), order_exact=seq_a == seq_b,
                    membership_exact=one.keys() == two.keys(), query_exact=sha(a["query"]) == sha(b["query"]),
                    key_tokens_changed=[x for x in common if sha(a["key"][one[x]]) != sha(b["key"][two[x]])],
                    value_tokens_changed=[x for x in common if sha(a["value"][one[x]]) != sha(b["value"][two[x]])],
                    native_output_words_changed=differing(a["stock"], b["stock"]),
                    fp64_bf16_words_changed=differing(ref_a, ref_b),
                    native_vs_fp64_words=differing(b["stock"], ref_b),
                    physical_pages=row["physical_pages"], hashes=row["hashes"],
                ))
            cases.append(dict(step=step, slot=slot, rows=rows, selected=details))
        result[rank] = cases
    return dict(ranks=result, verifier=previous["verifier"], restored_stream=previous["restored_stream"],
                all_four_predecessor_controls_exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "checkpoint", "frontier", "split", "repaired",
                 "recurrent_capture", "baseline", "verified"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
