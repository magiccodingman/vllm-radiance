"""Compare checkpoint-53 decoder block hashes under the focal replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_emissions import assess, read


def grade(panel):
    evidence = assess(panel)
    if not evidence["same_scheduled_input_by_checkpoint"][53]:
        raise ValueError("follow-up packet scheduled inputs changed")
    rows = [row for row in evidence["frames"] if row["computed_tokens_host"] == 53]
    observer = panel / "observer"
    by_rank = {}
    early = (observer / "target-decoder-followup-early").is_file()
    expected = (
        {f"exit.{layer:02d}.{part}" for layer in (0, 1)
         for part in ("residual", "block", "injection")} if early
        else {f"exit.{layer:02d}.block" for layer in range(40)}
    )
    if (observer / "target-ple1-decoder-tail").is_file():
        expected.update(f"exit.{layer:02d}.block" for layer in range(2, 40))
        expected.update(f"exit.{layer:02d}.{part}"
                        for layer in (2, 3, 4) for part in ("injection", "residual"))
    if (observer / "target-qsa3-followup").is_file():
        expected.update(f"exit.03.{part}" for part in ("block", "injection", "residual"))
        expected.update(f"layer3.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
        expected.update(f"qsa.{site}" for site in (
            "input", "raw-qkv", "effective-qkv", "selected", "main-query",
            "attention-result", "projection-input", "out_local", "out_replayed",
            "out_reduced", "projection-output",
        ))
    if (observer / "target-qsa7-followup").is_file():
        expected.update(f"exit.07.{part}" for part in ("block", "injection", "residual"))
        expected.update(f"exit.{layer:02d}.block" for layer in range(8, 13))
        expected.update(f"layer7.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
        expected.update(f"qsa7.{site}" for site in (
            "input", "raw-qkv", "effective-qkv", "selected", "main-query",
            "attention-result", "projection-input", "out_local", "out_reduced", "projection-output",
        ))
    gdn1 = (observer / "target-gdn1-followup").is_file()
    gdn2 = (observer / "target-gdn2-followup").is_file()
    gdn5 = (observer / "target-gdn5-followup").is_file()
    gdn6 = (observer / "target-gdn6-followup").is_file()
    if (observer / "target-gdn5-early-tail").is_file():
        expected.update(f"exit.{layer:02d}.block" for layer in range(6, 13))
    gdn8 = (observer / "target-gdn8-followup").is_file()
    frontier = 8 if gdn8 else 6 if gdn6 else 5 if gdn5 else None
    if frontier:
        expected.update(f"exit.{layer:02d}.{part}"
                        for layer in (range(4, frontier + 1) if not gdn8 else (8,))
                        for part in ("block", "injection", "residual"))
        if gdn8:
            expected.update(f"exit.{layer:02d}.block" for layer in (6, 7, 9, 10))
        expected.update(f"layer{frontier}.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
        expected.update(f"gdn{frontier}.{site}" for site in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local", "out_reduced",
        ))
    if gdn2:
        expected.update(f"exit.02.{part}" for part in ("block", "injection", "residual"))
        expected.update(f"layer2.{site}" for site in ("attention_input", "attention_result", "mlp_input"))
        expected.update(f"gdn.{site}" for site in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized",
            "out_local", "out_replayed", "out_reduced",
        ))
    if gdn1:
        expected.update(f"layer1.{site}" for site in ("attention_input", "attention_result", "mlp_input"))
    if (observer / "target-gdn1-operations").is_file():
        expected.update(f"gdn1.{site}" for site in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local",
        ))
    if (observer / "target-layer10-boundaries").is_file():
        expected.update(f"layer10.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
    gdn10 = (observer / "target-gdn10-operands").is_file()
    if gdn10:
        expected = {site for site in expected if not site.startswith(("gdn8.", "layer8."))}
        expected.update(f"gdn10.{site}" for site in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local", "out_reduced",
        ))
    if (observer / "target-checkpoint53-late-exits").is_file():
        expected.update(f"exit.{layer:02d}.block" for layer in range(11, 40))
    if (observer / "target-qsa11-followup").is_file():
        expected.update(f"layer11.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
        expected.update(f"qsa11.{site}" for site in (
            "input", "raw-qkv", "effective-qkv", "selected", "main-query",
            "attention-result", "projection-input", "out_local", "out_reduced",
            "projection-output",
        ))
    gdn12 = (observer / "target-gdn12-operands").is_file()
    if gdn12:
        expected = {site for site in expected if not site.startswith(("gdn10.", "layer10."))}
        expected.update(("exit.11.block", "exit.12.block"))
        expected.update(f"layer12.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
        expected.update(f"gdn12.{site}" for site in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local", "out_reduced",
        ))
    gdn13 = (observer / "target-gdn13-operands").is_file()
    if gdn13:
        expected = {site for site in expected if not site.startswith(("gdn12.", "layer12."))}
        expected.add("exit.13.block")
        expected.update(f"layer13.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
        expected.update(f"gdn13.{site}" for site in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "normalized_replayed",
            "out_local", "out_reduced",
        ))
    gdn14 = (observer / "target-gdn14-operands").is_file()
    if gdn14:
        expected = {site for site in expected if not site.startswith(("gdn13.", "layer13."))}
        expected.add("exit.14.block")
        expected.update(f"layer14.{site}" for site in (
            "input", "attention_input", "attention_result", "mlp_input", "mlp_result",
        ))
        expected.update(f"gdn14.{site}" for site in (
            "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local", "out_reduced",
        ))
    replay = (observer / "target-gdn1-output-replay").is_file()
    hc1 = (observer / "target-hc1-followup-replay").is_file()
    replay_sites = ["gdn1.out.53"] if replay else []
    if hc1:
        replay_sites += ["hc1.down.53", "hc1.up.53"]
        expected.update(f"hc1.{site}" for site in (
            "residual_in", "block_in", "injection_in", "residual_out", "norm", "down", "up",
        ))
    if (observer / "target-attn-hc8-followup").is_file():
        expected.update(f"attn_hc8.{site}" for site in (
            "residual_in", "block_in", "injection_in", "residual_out", "norm",
            "down", "silu", "up", "effective_up", "mixed",
        ))
    if (observer / "target-hc8-operands").is_file():
        expected.add("attn_hc8.injection_out")
    if (observer / "target-attn-hc1-followup").is_file():
        expected.update(f"attn_hc1.{site}" for site in (
            "residual_in", "block_in", "injection_in", "residual_out", "norm", "down", "up",
        ))
    if (observer / "target-ple1-followup").is_file():
        expected.update(("ple1.before", "ple1.after"))
    if (observer / "target-ple1-operations").is_file():
        expected.update(f"ple1.{site}" for site in (
            "embedding", "key", "value", "gated", "conv_input",
        ))
    canonical = (observer / "target-ple1-canonical").is_file()
    canonical_sites = ["ple1.kv.53"] if canonical else []
    if (observer / "target-gdn2-canonical").is_file():
        canonical_sites.append("gdn2.conv.53")
    if (observer / "target-gdn2-out-canonical").is_file():
        canonical_sites.append("gdn2.out.53")
    if (observer / "target-qsa3-out-canonical").is_file():
        canonical_sites.append("qsa3.out.53")
    if (observer / "target-gdn5-qkvz-canonical").is_file():
        canonical_sites.append("gdn5.qkvz.53")
    if (observer / "target-gdn5-out-canonical").is_file():
        canonical_sites.append("gdn5.out.53")
    if (observer / "target-gdn6-qkvz-canonical").is_file():
        canonical_sites.append("gdn6.qkvz.53")
    if (observer / "target-gdn8-qkvz-canonical").is_file():
        canonical_sites.append("gdn8.qkvz.53")
    if (observer / "target-gdn8-out-canonical").is_file():
        canonical_sites.append("gdn8.out.53")
    if (observer / "target-hc8-down-canonical").is_file():
        expected.update(("attn_hc8.injection_out", "attn_hc8.down_replayed"))
        canonical_sites.append("attn_hc8.down.53")
    if (observer / "target-gdn10-qkvz-canonical").is_file():
        canonical_sites.append("gdn10.qkvz.53")
    if (observer / "target-gdn10-out-canonical").is_file():
        canonical_sites.append("gdn10.out.53")
    if (observer / "target-qsa11-q-gate-canonical").is_file():
        canonical_sites.append("qsa11.q_gate.53")
    if (observer / "target-qsa11-out-canonical").is_file():
        canonical_sites.append("qsa11.out.53")
    if (observer / "target-gdn12-qkvz-canonical").is_file():
        canonical_sites.append("gdn12.qkvz.53")
    if (observer / "target-gdn12-norm-canonical").is_file():
        canonical_sites.append("gdn12.norm.53")
    if (observer / "target-gdn12-out-canonical").is_file():
        canonical_sites.append("gdn12.out.53")
    if (observer / "target-gdn13-qkvz-canonical").is_file():
        canonical_sites.append("gdn13.qkvz.53")
    if (observer / "target-gdn14-qkvz-canonical").is_file():
        canonical_sites.append("gdn14.qkvz.53")
    if (observer / "target-gdn14-out-canonical").is_file():
        canonical_sites.append("gdn14.out.53")
    replay_receipts = {}
    for site in replay_sites + canonical_sites:
        for path in observer.glob(f"family-rank-*-{site}.json"):
            receipt = read(path)
            key = receipt["rank"], receipt["step"], site
            if key in replay_receipts or receipt["site"] != site:
                raise ValueError("invalid duplicate layer-1 replay receipt")
            replay_receipts[key] = receipt
    if (observer / "target-checkpoint53-late-exits").is_file():
        expected = {site for site in expected if site.startswith("exit.") and site.endswith(".block")}
    for row in rows:
        rank, step = row["rank"], row["step"]
        suffix = f"rank-{rank}-step-{step:03}.json"
        layer = read(observer / f"target-layer-{suffix}")
        packet = read(observer / f"packet-{suffix}")
        sites = layer["sites"]
        if (layer["rank"] != rank or layer["step"] != step or layer["slot"] != row["slot"]
                or layer["owner"] != packet["owners"][row["slot"]] or sites.keys() != expected
                or any(len(values) != 4 for values in sites.values())):
            raise ValueError("incomplete or misaligned follow-up decoder capture")
        for canonical_site in canonical_sites:
            receipt = replay_receipts.pop((rank, step, canonical_site))
            if (receipt["owner"] != layer["owner"] or receipt["slot"] != row["slot"]
                    or not all(receipt[field] == [True] * 4
                               for field in ("input_exact", "stock_exact", "replay_exact", "peer_exact"))):
                raise ValueError(f"canonical receipt failed operand, output or peer checks: {canonical_site}")
        if replay and row["owners"] == 2:
            row["output_replay"] = {}
            for site in replay_sites:
                receipt = replay_receipts.pop((rank, step, site))
                exact = all(receipt["input_exact"])
                if (receipt["owner"] != layer["owner"] or receipt["slot"] != row["slot"]
                        or not all(receipt["peer_exact"])
                        or (exact and not all(receipt["replay_exact"]))
                        or (not exact and (site == "gdn1.out.53"
                                          or receipt["replay_exact"] != receipt["stock_exact"]))):
                    raise ValueError(f"layer-1 replay did not preserve focal and peer contracts: {site}")
                row["output_replay"][site] = receipt
        state = None
        if gdn1 or gdn2 or frontier:
            state_layer = (14 if gdn14 else 13 if gdn13 else 12 if gdn12 else 10 if gdn10
                           else frontier or (2 if gdn2 else 1))
            receipt = read(observer / f"gdn-{suffix}")
            (state,) = receipt["states"]
            if (receipt["layer"] != state_layer or receipt["rank"] != rank or receipt["step"] != step
                    or receipt["owner_slots"] != [row["slot"]]
                    or receipt["query_starts"] != packet["query_starts"]):
                raise ValueError(f"layer-{state_layer} state did not match its verifier packet")
        by_rank.setdefault(rank, []).append((row, sites, state))
    if replay_receipts:
        raise ValueError("unexpected layer-1 replay receipt")
    comparisons = []
    for rank, frames in sorted(by_rank.items()):
        solo = [(r, s, state) for r, s, state in frames if r["owners"] == 1]
        paired = [(r, s, state) for r, s, state in frames if r["owners"] == 2]
        for mixed, measured, mixed_state in paired:
            for control, baseline, solo_state in solo:
                if early:
                    comparison = {"different_exits": [
                        site for site in sorted(expected) if measured[site] != baseline[site]
                    ]}
                else:
                    comparison = {"different_blocks": [
                        layer for layer in range(40)
                        if measured[f"exit.{layer:02d}.block"] != baseline[f"exit.{layer:02d}.block"]
                    ]}
                if canonical:
                    comparison["verifier_exact"] = {
                        field: mixed["score_hashes"][field] == control["score_hashes"][field]
                        for field in ("hidden", "target_logits")
                    }
                if gdn1 or gdn2 or frontier:
                    comparison["entry_state_exact"] = {
                        field: mixed_state[field] == solo_state[field]
                        for field in ("convolution_sha256", "recurrent_sha256", "accepted_tokens")
                    }
                comparisons.append({
                    "rank": rank, "paired_step": mixed["step"], "solo_step": control["step"],
                    **comparison,
                    **({"output_replay": mixed["output_replay"]} if replay else {}),
                })
    return {"checkpoint": 53, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.panel), indent=2))


if __name__ == "__main__":
    main()
