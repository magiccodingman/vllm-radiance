"""Grade independently rounded block-four QKV and actual native state reads."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_block4 import assess as assess_frontier
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


def assess(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline, verified,
           candidate, output_trial, predecessor, block4, projections, *, partial_placement=False):
    current = assess_frontier(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline,
                              verified, candidate, output_trial, predecessor, partial_placement=partial_placement)
    before = read(block4)
    reference = read(projections)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    results = {}
    for rank, cases in current["ranks"].items():
        old_cases = before["ranks"][str(rank)]
        stock_cases = reference["ranks"][str(rank)]["projections"]["qkvz"]["cases"]
        weight = checkpoint_weight(checkpoint, rank, layer=4)
        frames = []
        state_rows = []
        exact = None
        for layout, case, old, control in zip(placements, cases, old_cases, stock_cases, strict=True):
            step, slot, rows = layout
            if any(case["writer_sites"].get(site) != digest for site, digest in old["writer_sites"].items()):
                raise ValueError("block-four experiment changed the earlier token-45 producer")
            for site, hashes in old["sites"].items():
                if site == "gdn4.qkvz_raw":
                    break
                if hashes != case["sites"][site]:
                    raise ValueError(f"block-four QKV experiment changed its predecessor at {site}")
            _, frame = capture(observer, rank, *layout, sha(weight), family="block4", kind="qkvz")
            if (sha(frame["input"]), sha(frame["stock"])) != (control["input_sha256"], control["stock_sha256"]):
                raise ValueError("block-four live stock operands or result differ from the retained witness")
            if exact is None:
                exact, accounting = certify_tiled_fp64_bf16_projection(frame["input"], weight)
                if sha(exact) != reference["ranks"][str(rank)]["projections"]["qkvz"]["reference_sha256"]:
                    raise ValueError("block-four CPU reference did not reproduce")
            qkv = exact[:, :4096]
            patched = frame["stock"].clone()
            patched[:, :4096] = qkv
            receipt = read(observer / f"dictionary-gdn4-qkv-rank-{rank}-step-{step:03}.json")
            if (receipt != dict(step=step, slot=slot, rows=rows, qkv_sha256=sha(qkv), z_and_peers_exact=True)
                    or fingerprint(observer, rank, step, slot, "gdn4.qkvz_effective") != [sha(row) for row in patched]
                    or fingerprint(observer, rank, step, slot, "gdn4.qkv") != [sha(row) for row in qkv]):
                raise ValueError("block-four QKV intervention failed focal, Z or peer fidelity")
            name = observer / f"dictionary-gdn4-state-rank-{rank}-step-{step:03}"
            state = read(name.with_suffix(".json"))
            packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
            if ((state["rank"], state["step"], state["slot"]) != (rank, step, slot) or len(state["indices"]) != 4
                    or not 1 <= state["accepted"] <= 4 or packet["query_starts"][slot:slot + 2] != [slot * 4, slot * 4 + 4]):
                raise ValueError("block-four saved-state read lost its sealed owner or span")
            data = torch.load(BytesIO(private_bytes(name.with_suffix(".pt"), 2 * 1024**2)),
                              weights_only=True, map_location="cpu")
            count = state["accepted"]
            history = data["history"][:, count - 1:count + 2]
            recurrent = data["recurrent"]
            if (data["history"].shape != (4096, 6) or recurrent.shape != (16, 128, 128)
                    or data["history"].dtype != torch.bfloat16 or recurrent.dtype != torch.float32
                    or sha(data["history"]) != state["full_history_sha256"]
                    or sha(history) != state["history_sha256"] or sha(recurrent) != state["recurrent_sha256"]):
                raise ValueError("block-four native state payload failed authentication")
            state_rows.append((state, history, recurrent))
            frames.append(dict(step=step, slot=slot, rows=rows, positions_different=case["positions_different"]))
        solo_state, solo_history, solo_recurrent = state_rows[0]
        for frame, (state, history, recurrent) in zip(frames, state_rows, strict=True):
            frame["state"] = dict(state, accepted_exact=state["accepted"] == solo_state["accepted"],
                                  history_words_different=[differing(a.contiguous(), b.contiguous())
                                                           for a, b in zip(history.T, solo_history.T, strict=True)],
                                  recurrent_words_different_by_head=(
                                      (recurrent.view(torch.int32) != solo_recurrent.view(torch.int32))
                                      .flatten(1).count_nonzero(dim=1).tolist()
                                  ))
        results[rank] = dict(qkv_sha256=sha(exact[:, :4096]), certified_words=sum(a["words"] for a in accounting),
                             frames=frames)
    return dict(ranks=results, verifier=current["verifier"], restored_stream=current["restored_stream"],
                all_four_predecessor_controls_exact=current["all_four_predecessor_controls_exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "stock", "checkpoint", "frontier", "split", "repaired", "recurrent_capture",
                "baseline", "verified", "candidate", "output_trial", "predecessor", "block4", "projections"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--partial-placement", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
