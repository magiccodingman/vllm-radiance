"""Separate authentic rank-zero history from rank-one output GEMM drift."""

import argparse
import json
import os
from pathlib import Path

import torch

from assess_gdn29_packed_reference import error_envelope
from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_block2_qkv_partial import assess as assess_predecessor
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import differing, sha


def assess(root, control, checkpoint, frontier, prior_receipt, *, plan=None):
    predecessor = assess_predecessor(root, control, checkpoint, frontier)
    prior = read(prior_receipt)
    if predecessor["ranks"][0][:2] != prior["ranks"]["0"][:2] or predecessor["ranks"][1][:2] != prior["ranks"]["1"][:2]:
        raise ValueError("split trace did not reproduce the first pair with exact frozen native state")
    if not all(case["frozen_native_state_exact"]
               for cases in predecessor["ranks"].values() for case in cases[:2]):
        raise ValueError("first pair lost its exact native state coordinates")
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    histories = []
    projections = []
    weight = out_weight(checkpoint, 1, layer=2, projection="linear_attn.out_proj")
    weight_hash = sha(weight)
    for step, slot, rows in placements:
        name = f"dictionary-gdn2-history-step-{step:03}"
        receipt = read(observer / f"{name}.json")
        payload = private_bytes(observer / f"{name}.raw", 4096 * 6 * 2)
        full = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(4096, 6)
        window = receipt["window"]
        if ((step, slot) != (receipt["step"], receipt["slot"])
                or len(receipt["indices"]) != 4 or not 0 <= window < 4
                or not all(0 < i < receipt["capacity"] for i in receipt["indices"])
                or sha(full) != receipt["full_sha256"]):
            raise ValueError("rank-zero history coordinates or raw state failed authentication")
        history = full[:, window:window + 3]
        if sha(history) != receipt["history_sha256"]:
            raise ValueError("observed history does not reconstruct from the live slot")
        histories.append((receipt, full, history))
        _, projection = capture(observer, 1, step, slot, rows, weight_hash, family="gdn2", kind="out")
        if [sha(row) for row in projection["input"]] != fingerprint(observer, 1, step, slot, "gdn.normalized"):
            raise ValueError("rank-one captured GEMM input differs from the normalized output")
        projections.append(projection)

    solo, mixed = histories[:2]
    if solo[0]["window"] != mixed[0]["window"]:
        raise ValueError("rank-zero convolution consumed a different logical history offset")
    stock_solo = projections[0]
    if any(differing(stock_solo["input"], frame["input"]) for frame in projections):
        raise ValueError("rank-one projection focal inputs differ")
    exact, accounts = certify_tiled_fp64_bf16_projection(stock_solo["input"], weight)
    if plan is not None:
        history_mask = torch.nonzero(solo[2].view(torch.uint16) != mixed[2].view(torch.uint16)).tolist()
        if len(history_mask) != 2:
            raise ValueError("unexpected convolution history mask")
        history = [{"channel": channel, "column": solo[0]["window"] + column,
                    "stock": int(mixed[2].view(torch.uint16)[channel, column]),
                    "solo": int(solo[2].view(torch.uint16)[channel, column])}
                   for channel, column in history_mask]
        manifest = dict(
            history=history, window=solo[0]["window"],
            history_stock_sha256=mixed[0]["history_sha256"], history_solo_sha256=solo[0]["history_sha256"],
            conv_input_sha256=fingerprint(observer, 0, *placements[0][:2], "gdn.qkv"),
            conv_stock_by_step={str(role["control_step"]): fingerprint(observer, 0, step, slot, "gdn.conv")
                                for role, (step, slot, _) in zip(assessed_placements(observer)[1], placements, strict=True)},
            out=dict(weight_sha256=weight_hash, input_sha256=sha(stock_solo["input"]), exact_sha256=sha(exact),
                     stock_by_step={str(role["control_step"]): sha(frame["stock"])
                                    for role, frame in zip(assessed_placements(observer)[1], projections, strict=True)}),
        )
        for name, payload in (
            ("gdn2-split-reference.json", json.dumps(manifest, sort_keys=True).encode()),
            ("gdn2-out-reference.raw", exact.contiguous().view(torch.uint8).numpy().tobytes()),
        ):
            with open(plan / name, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                stream.write(payload)
    return dict(
        full_gate_passed=False, first_pair_exact_native_block_zero=True, predecessor=predecessor,
        rank_zero_history=dict(
            receipts=[item[0] for item in histories],
            first_pair_full_words_different=differing(solo[1], mixed[1]),
            first_pair_consumed_words_different=[
                differing(a.contiguous(), b.contiguous())
                for a, b in zip(solo[2].T, mixed[2].T, strict=True)
            ]),
        rank_one_output=dict(
            weight_sha256=weight_hash, input_sha256=sha(stock_solo["input"]), exact_sha256=sha(exact),
            certified_words=sum(item["words"] for item in accounts),
            cases=[dict(step=step, slot=slot, rows=rows, stock_sha256=sha(frame["stock"]),
                        stock_vs_solo=[differing(a, b) for a, b in zip(frame["stock"], stock_solo["stock"], strict=True)],
                        stock_vs_exact=[differing(a, b) for a, b in zip(frame["stock"], exact, strict=True)],
                        error_envelope=error_envelope(frame["stock"], exact))
                   for (step, slot, rows), frame in zip(placements, projections, strict=True)]),
        restored_stream=predecessor["restored_stream"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "checkpoint", "frontier", "prior_receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.control, args.checkpoint, args.frontier, args.prior_receipt,
                            plan=args.plan), indent=2))
