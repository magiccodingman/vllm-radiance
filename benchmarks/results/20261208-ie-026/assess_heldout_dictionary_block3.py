"""Localize the natural verifier's first block-three difference."""

import argparse
import json
import os
from pathlib import Path

import torch

from assess_heldout_dictionary_block2_recurrent import assess as assess_recurrent
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import differing, sha
from replay_qsa3_qkv import checkpoint_qkv
from replay_qwen4_hc_projection import load_weight


HC = ("residual_in", "block_in", "injection_in", "residual_out", "norm", "down_packed", "silu", "up")
STAGES = (
    "layer3.input", "successor.layer3.carried_block", "successor.layer3.carried_injection",
    *(f"attn_hc3.{site}" for site in HC),
    "layer3.attention_input", "qsa.input", "qsa.raw-qkv", "qsa.effective-qkv",
    "qsa.query", "qsa.key", "qsa.value", "qsa.gate", "qsa.selected", "qsa.main-query",
    "qsa.attention-result", "qsa.projection-input", "qsa.local-projection-input", "qsa.out_local",
    "qsa.out_replayed", "qsa.out_reduced", "qsa.projection-output", "layer3.attention_result",
    *(f"mlp_hc3.{site}" for site in HC),
    "layer3.mlp_input", "successor.layer3.moe.input", "successor.layer3.moe.router_logits",
    "successor.layer3.moe.topk_ids", "successor.layer3.moe.topk_weights", "successor.layer3.moe.routed",
    "successor.layer3.shared.gate-up.input", "successor.layer3.shared.gate-up.output",
    "successor.layer3.shared.down.input", "successor.layer3.shared.down.output",
    "successor.layer3.shared.gate.input", "successor.layer3.shared.gate.output",
    "successor.layer3.moe.shared", "layer3.mlp_result", "exit.03.block",
)
REQUIRED = {"layer3.input", "layer3.attention_input", "qsa.raw-qkv", "qsa.out_local",
            "layer3.attention_result", "layer3.mlp_input", "layer3.mlp_result", "exit.03.block"}


def assess(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, predecessor, verified, *, plan=None):
    previous = assess_recurrent(root, stock, checkpoint, frontier, split, repaired,
                                candidate=recurrent_capture, verified_frontier=verified)
    frozen = read(predecessor)
    for field in ("recurrent_reads", "history_word_head_map", "recurrent_intervention", "verifier"):
        if json.loads(json.dumps(previous[field])) != frozen[field]:
            raise ValueError(f"block-three observation changed sealed {field}")
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    ranks = {}
    hc = {f"{branch}-down": load_weight(checkpoint, layer=3, branch=branch)[0] for branch in ("attn", "mlp")}
    for rank in (0, 1):
        cases = []
        for step, slot, rows in placements:
            sites = {site: fingerprint(observer, rank, step, slot, site) for site in STAGES
                     if (observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json").is_file()}
            if not REQUIRED <= sites.keys() or (cases and sites.keys() != cases[0]["sites"].keys()):
                raise ValueError("missing or inconsistent block-three trace coverage")
            cases.append(dict(step=step, slot=slot, rows=rows, sites=sites))
        base = cases[0]["sites"]
        for case in cases:
            case["differences"] = {
                site: [46 + i for i, (left, right) in enumerate(zip(base[site], words, strict=True)) if left != right]
                for site, words in case["sites"].items() if words != base[site]
            }
        projections = {}
        for kind, weight in {**hc, "qkv": checkpoint_qkv(checkpoint, rank, layer=3),
                             "out": out_weight(checkpoint, rank, layer=3)}.items():
            frames = [capture(observer, rank, *layout, sha(weight), family="block3", kind=kind)[1]
                      for layout in placements]
            solo = frames[0]
            exact, accounts = certify_tiled_fp64_bf16_projection(solo["input"], weight)
            comparisons = []
            for (step, slot, rows), frame in zip(placements, frames, strict=True):
                matched = [sha(a) == sha(b) for a, b in zip(solo["input"], frame["input"], strict=True)]
                comparison = dict(
                    step=step, slot=slot, rows=rows, input_sha256=sha(frame["input"]), stock_sha256=sha(frame["stock"]),
                    input_rows_exact=matched,
                    stock_vs_solo=[differing(a, b) for a, b in zip(solo["stock"], frame["stock"], strict=True)],
                    stock_vs_exact_at_matched_rows=[differing(a, b) if same else None
                                                   for a, b, same in zip(frame["stock"], exact, matched, strict=True)],
                )
                if kind == "qkv":
                    comparison["changed_words_by_packed_section"] = {
                        name: [differing(a, b) for a, b in zip(
                            solo["stock"][:, section], frame["stock"][:, section], strict=True
                        )] for name, section in (
                            ("query_and_gate", slice(0, 4096)),
                            ("key", slice(4096, 4352)),
                            ("value", slice(4352, 4608)),
                        )
                    }
                comparisons.append(comparison)
            if plan is not None and (rank, kind) == (1, "qkv"):
                mixed = frames[1]["stock"]
                match = torch.nonzero(solo["stock"].view(torch.int16) != mixed.view(torch.int16)).tolist()
                if len(match) != 1 or match[0][0] != 2 or not 4352 <= match[0][1] < 4608:
                    raise ValueError("QSA value plan requires exactly one retained value word at position 48")
                row, column = match[0]
                if (sha(exact) != sha(solo["stock"]) or sha(mixed) != sha(frames[2]["stock"])
                        or any(sha(f["input"]) != sha(solo["input"]) for f in frames)):
                    raise ValueError("QSA value plan lost exact operands or repeated mixed geometry")
                cell = dict(row=row, column=column, weight_sha256=sha(weight), input_sha256=sha(solo["input"]),
                            exact_sha256=sha(exact), stock_sha256=sha(mixed),
                            word=int(exact.view(torch.uint16)[row, column]))
                with open(plan / "qsa3-v-reference.json", "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                    json.dump(cell, stream, sort_keys=True)
            projections[kind] = dict(weight_sha256=sha(weight), solo_reference_sha256=sha(exact),
                                     certified_solo_words=sum(x["words"] for x in accounts), comparisons=comparisons)
        ranks[rank] = dict(frontier=cases, projections=projections)
    return dict(ranks=ranks, verifier=previous["verifier"], restored_stream=previous["restored_stream"],
                all_four_predecessor_controls_exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "checkpoint", "frontier", "split", "repaired", "recurrent_capture",
                 "predecessor", "verified"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
