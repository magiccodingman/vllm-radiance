"""Grade the strictly rejected layer-30 stock replay as causal evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


PIN = "43bdfb0315e259f5d0f8855c5cde4684f752a8544b8f14d91f0d739421ea9b6d"
SITES = ("layer30.attention_input", "gdn30.qkv", "layer30.attention_result",
         "layer30.mlp_input", "exit.30.residual", "exit.30.block", "exit.30.injection")


def read(path):
    return json.loads(path.read_text())


def frames(root, required_sites=SITES):
    values = {}
    for path in sorted((root / "observer").glob("target-layer-rank-*.json")):
        frame = read(path)
        rank, step, slot = (frame[k] for k in ("rank", "step", "slot"))
        suffix = f"rank-{rank}-step-{step:03}.json"
        packet = read(root / "observer" / f"packet-{suffix}")
        verifier = read(root / "observer" / f"target-verifier-{suffix}")
        start, stop = packet["query_starts"][slot:slot + 2]
        signature = (rank, slot, len(packet["owners"]), packet["input_hmac"][slot],
                     tuple(packet["positions"][start:stop]), tuple(packet["query_starts"]))
        if (frame["owner"] != packet["owners"][slot] or frame["owner"] != verifier["owner"]
                or verifier["slot"] != slot or stop-start != 4 or packet["graph_mode"] != "NONE"
                or packet["positions"][start:stop] != [49, 50, 51, 52]
                or any(len(frame["sites"][site]) != 4 for site in required_sites)):
            raise ValueError(f"invalid focal frame {path.name}")
        values.setdefault(signature, []).append((frame, verifier))
    if sum(map(len, values.values())) != 8:
        raise ValueError("expected four matched frames per rank")
    return values


def entry_state(root, frame):
    rank, step, slot = (frame[k] for k in ("rank", "step", "slot"))
    packet = read(root / "observer" / f"packet-rank-{rank}-step-{step:03}.json")
    state = read(root / "observer" / f"gdn-rank-{rank}-step-{step:03}.json")
    row, = state["states"]
    slots = row["indices"]
    accepted = row["accepted_tokens"]
    if (state["rank"] != rank or state["step"] != step or state["layer"] != 30
            or state["kernel_width"] != 4 or state["owner_slots"] != [slot]
            or state["owners"] != len(packet["owners"])
            or state["query_starts"] != packet["query_starts"]
            or len(slots) != 4 or not 1 <= accepted <= 4
            or not 0 < slots[0] < state["conv_slots"]
            or not 0 < slots[accepted - 1] < state["recurrent_slots"]
            or row["history_window"] != [accepted - 1, accepted + 2]
            or accepted + 2 > state["history_tokens"]):
        raise ValueError("invalid layer-30 GDN state owner or read span")
    return row



def grade(baseline, trial):
    wire = {wave: sha256((trial / f"{wave}.json").read_bytes()).hexdigest()
            for wave in ("off-before", "on", "off-after")}
    output_replay = (trial / "observer" / "target-gdn30-out-solo-replay").is_file()
    if output_replay:
        if (trial / "diagnostic-on.sha256").read_text().strip() != wire["on"]:
            raise ValueError("missing or changed diagnostic on-wave receipt")
    elif wire["on"] != PIN or (trial / "rejected-on-retained.sha256").read_text().strip() != PIN:
        raise ValueError("pinned rejected on wave changed")
    if (any((trial / f"{wave}.json").read_bytes() != (baseline / f"{wave}.json").read_bytes()
                   for wave in ("off-before", "off-after"))
            or (trial / "observer-key").read_bytes() != (baseline / "observer-key").read_bytes()):
        raise ValueError("rejected-wire or frozen control identity failed")
    observer = trial / "observer"
    downstream = (observer / "target-gdn30-post-attention-frontier").is_file()
    exit_frontier = (observer / "target-gdn30-exit-frontier").is_file()
    layer31 = (observer / "target-layer31-boundary").is_file()
    extra_sites = ()
    if layer31:
        extra_sites = tuple(f"layer31.{site}" for site in ("attention_input", "attention_result", "mlp_input"))
    elif exit_frontier:
        extra_sites = tuple(f"exit.31.{part}" for part in ("residual", "block", "injection"))
    if (observer / "target-gdn30-conv-frontier").is_file():
        extra_sites += ("gdn30.a", "gdn30.b", "gdn30.conv")
    if not downstream:
        if (observer / "target-gdn30-norm-frontier").is_file():
            extra_sites += ("gdn30.normalized",)
        if (observer / "target-gdn30-local-frontier").is_file():
            extra_sites += ("gdn30.out_local",)
    entry = (observer / "target-gdn30-entry").is_file()
    focused = (observer / "target-gdn30-norm-budget-focal").is_file()
    omitted = ()
    if focused:
        omitted = ("exit.30.residual", "exit.30.injection")
        if not downstream:
            omitted += ("layer30.mlp_input", "exit.30.block")
    if exit_frontier:
        omitted = ("layer30.mlp_input", "exit.30.block") + tuple(
            f"exit.{layer}.{part}" for layer in (28, 29) for part in ("residual", "block", "injection")
        )
    if (observer / "target-qsa31-frontier").is_file():
        omitted += ("exit.30.residual", "exit.30.injection", "layer31.mlp_input")
        extra_sites = tuple(site for site in extra_sites if site not in omitted)
        extra_sites += tuple(f"qsa31.{site}" for site in (
            "raw-qkv", "selected", "attention-result", "projection-input", "out_local",
        ))
    if focused and not (observer / "target-gdn30-norm-frontier").is_file():
        raise ValueError("focal budget trial is missing its normalization capture marker")
    if downstream and not output_replay:
        raise ValueError("post-attention frontier requires the output replay")
    sites = tuple(site for site in SITES if site not in omitted)
    previous = frames(baseline)
    if (observer / "target-decoder-tail-frontier").is_file():
        sites = ("layer30.attention_result",)
        extra_sites = ("layer31.attention_result",) + tuple(
            f"exit.{layer}.block" for layer in range(31, 40)
        )
        tail_after33 = (observer / "target-decoder-tail-after33").is_file()
        if not tail_after33 and (observer / "target-layer33-boundary").is_file():
            extra_sites = ("layer31.attention_result", "exit.33.block") + tuple(
                f"exit.{layer}.{part}" for layer in (31, 32)
                for part in ("residual", "block", "injection")
            ) + tuple(f"layer33.{part}" for part in ("attention_input", "attention_result", "mlp_input"))
        if not tail_after33 and (observer / "target-gdn33-frontier").is_file():
            extra_sites = ("layer31.attention_result", "layer33.attention_input", "layer33.attention_result")
            extra_sites += tuple(f"gdn33.{site}" for site in (
                "qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local",
            ))
        if (observer / "target-layer39-boundary").is_file():
            extra_sites = ("layer31.attention_result", "exit.39.block") + tuple(
                f"exit.38.{site}" for site in ("residual", "block", "injection")
            ) + tuple(f"layer39.{site}" for site in ("attention_input", "attention_result", "mlp_input"))
        if (observer / "target-hc39-frontier").is_file():
            extra_sites = tuple(site for site in extra_sites if not site.startswith("exit.38."))
            extra_sites += tuple(f"hc39.{site}" for site in (
                "residual_in", "block_in", "injection_in", "residual_out", "norm", "down", "up",
            ))
        if (observer / "target-hc39-replay").is_file():
            extra_sites = tuple(site for site in extra_sites if site not in {
                "hc39.residual_in", "hc39.block_in", "hc39.injection_in",
            })
        if (observer / "target-final-mixer-frontier").is_file():
            extra_sites = ("layer31.attention_result",) + tuple(
                f"final.{site}" for site in ("residual_in", "block_in", "injection_in", "multistream", "sample")
            )
        if (observer / "target-lm-head-frontier").is_file():
            extra_sites += ("lm-head.local",)
        if (observer / "target-lm-head-operands").is_file():
            extra_sites += ("lm-head.hidden",)
        omitted = tuple(sorted({
            site for rows in previous.values() for frame, _ in rows for site in frame["sites"]
            if site not in sites + extra_sites
        }))
    live = frames(trial, sites + extra_sites)
    if omitted and any(site in frame["sites"] for rows in live.values()
                       for frame, _ in rows for site in omitted):
        raise ValueError("focal budget trial captured an excluded site")
    if previous.keys() != live.keys():
        raise ValueError("focal packet identity changed")
    qsa_operations = [site for marker, site in (
        ("target-qsa31-qkv-replay", "31.self_attn.attn.qkv"),
        ("target-qsa31-out-replay", "31.self_attn.o_proj.out"),
    ) if (observer / marker).is_file()]
    operations = ["30.linear_attn.qkvz"]
    if output_replay:
        operations.append("30.linear_attn.out_proj.out")
    gdn33_operations = [site for marker, site in (
        ("target-gdn33-qkvz-replay", "33.linear_attn.qkvz"),
        ("target-gdn33-out-replay", "33.linear_attn.out_proj.out"),
    ) if (observer / marker).is_file()]
    operations += qsa_operations + gdn33_operations
    late_operations = [
        f"{layer}.{site}"
        for layer in range(34, 40)
        for site in (("self_attn.attn.qkv", "self_attn.o_proj.out") if layer in (35, 39)
                     else ("linear_attn.qkvz", "linear_attn.out_proj.out"))
    ] if (observer / "target-late-projection-replay").is_file() else []
    if (observer / "target-hc39-replay").is_file():
        late_operations.extend(f"39.mlp_hyper_connection.input_mix_weight_up.{kind}"
                               for kind in ("down", "up"))
    if (observer / "target-lm-head-replay").is_file():
        operations.append("lm-head.local")
    family = {}
    for path in (trial / "observer").glob("family-rank-*.json"):
        row = read(path)
        if row["site"] in operations or row["site"] in late_operations:
            key = row["rank"], row["step"], row["site"]
            if key in family:
                raise ValueError("duplicate layer-30 substitution receipt")
            family[key] = row
    results = []
    solo = {}
    for signature, prior_rows in previous.items():
        rank, slot, count, *_ = signature
        for (prior, old_v), (actual, new_v) in zip(prior_rows, live[signature], strict=True):
            upstream = {site for site in prior["sites"]
                        if site not in omitted and (site not in SITES or site == "layer30.attention_input")}
            if any(prior["sites"][site] != actual["sites"].get(site) for site in upstream):
                raise ValueError("common upstream stage changed")
            if count == 1:
                if any(prior["sites"][site] != actual["sites"].get(site) for site in prior["sites"] if site not in omitted):
                    raise ValueError("stock solo layer receipts changed")
                if (old_v["hashes"]["target_logits"] != new_v["hashes"]["target_logits"]
                        or old_v["accepted_wire_hmac"] != new_v["accepted_wire_hmac"]):
                    raise ValueError("stock solo verifier changed")
                solo.setdefault(rank, []).append((actual, new_v))
                continue
            receipts = {}
            for operation in operations:
                receipt = family.pop((rank, actual["step"], operation))
                receipts[operation] = receipt
                if (receipt["slot"] != slot or receipt["owner"] != actual["owner"]
                        or not all(receipt["input_exact"]) or not all(receipt["replay_exact"])
                        or not all(receipt["peer_exact"])):
                    raise ValueError(f"layer-30 substitution failed its focal or peer contract: {operation}")
            late_receipts = []
            for operation in late_operations:
                receipt = family.pop((rank, actual["step"], operation))
                exact_input = all(receipt["input_exact"])
                if (receipt["slot"] != slot or receipt["owner"] != actual["owner"]
                        or not all(receipt["peer_exact"])
                        or (exact_input and not all(receipt["replay_exact"]))
                        or (not exact_input and receipt["replay_exact"] != receipt["stock_exact"])):
                    raise ValueError(f"late projection replay violated its guarded contract: {operation}")
                late_receipts.append(receipt)
            row = receipts[operations[0]]
            results.append((rank, prior, actual, old_v, new_v, row, receipts, late_receipts))
    if family or len(results) != 4 or any(len(solo[rank]) != 2 for rank in (0, 1)):
        raise ValueError("incomplete paired substitution or solo evidence")
    entry_comparisons = []
    if entry:
        if len(list((trial / "observer").glob("gdn-rank-*-step-*.json"))) != 8:
            raise ValueError("incomplete focal GDN state inventory")
        for rank, _, actual, _, _, _, _, _ in results:
            paired = entry_state(trial, actual)
            for control, _ in solo[rank]:
                reference = entry_state(trial, control)
                entry_comparisons.append({
                    "rank": rank, "solo_step": control["step"], "paired_step": actual["step"],
                    "accepted": [reference["accepted_tokens"], paired["accepted_tokens"]],
                    "convolution_history_exact":
                        reference["convolution_sha256"] == paired["convolution_sha256"],
                    "recurrent_state_exact": reference["recurrent_sha256"] == paired["recurrent_sha256"],
                })
    return {"wire_sha256": wire, "strict_wire_accepted": False,
            "output_replay": output_replay,
            "entry_comparisons": entry_comparisons, "omitted_sites": list(omitted), "paired": [
        {"rank": rank, "step": actual["step"], "slot": actual["slot"],
         "stock_projection_differing_rows": [i for i, equal in enumerate(row["stock_exact"]) if not equal],
         "changed_boundaries": [site for site in sites if prior["sites"][site] != actual["sites"][site]],
         "differing_from_solo": [
             {"solo_step": control["step"],
              "layer30": [site for site in sites + extra_sites
                          if actual["sites"][site] != control["sites"][site]],
              "verifier_hidden_exact": new_v["hashes"]["hidden"] == sv["hashes"]["hidden"],
              "raw_target_logits_exact": new_v["hashes"]["target_logits"] == sv["hashes"]["target_logits"],
              "accepted_ids_exact": new_v["accepted_wire_hmac"] == sv["accepted_wire_hmac"]}
             for control, sv in solo[rank]
         ],
         "output_replay_receipt": receipts.get("30.linear_attn.out_proj.out"),
         "qsa_replay_receipts": [receipts[site] for site in qsa_operations],
         "gdn33_replay_receipts": [receipts[site] for site in gdn33_operations],
         "late_projection_receipts": late_receipts,
         "lm_head_replay_receipt": receipts.get("lm-head.local"),
         "raw_target_logits_changed": old_v["hashes"]["target_logits"] != new_v["hashes"]["target_logits"],
         "accepted_ids_changed": old_v["accepted_wire_hmac"] != new_v["accepted_wire_hmac"]}
        for rank, prior, actual, old_v, new_v, row, receipts, late_receipts in results
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.baseline, args.trial), indent=2))


if __name__ == "__main__":
    main()
