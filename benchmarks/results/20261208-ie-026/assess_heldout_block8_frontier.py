"""Compare the passive block-eight trace against the prior guarded QSA7 run."""

import argparse
import json
from pathlib import Path

from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read


BLOCK_EIGHT = (
    "layer8.input", "layer8.carried_block", "layer8.carried_injection",
    "layer8.attention_input", "gdn8.qkv", "gdn8.a", "gdn8.b",
    "gdn8.conv", "gdn8.recurrent", "gdn8.z", "gdn8.normalized",
    "gdn8.out_local", "gdn8.out_reduced", "layer8.attention_result",
    "layer8.mlp_input", "layer8.mlp_result", "exit.08.block",
)
REQUIRED = {"layer8.input", "layer8.carried_block", "layer8.carried_injection",
            "layer8.attention_input", "layer8.attention_result", "exit.08.block"}


def assess(root, previous, checkpoint=None):
    restored = read(root / "restored-stream.json")
    if not (restored["done"] and restored["content_chunks"] and restored["finish_events"]):
        raise ValueError("experimental endpoint stream did not restore")
    for wave in ("off-before", "off-after"):
        file = f"panel-1/{wave}-positions.json"
        if (root / file).read_bytes() != (previous / file).read_bytes():
            raise ValueError("passive capture changed observer-off output")

    observer = root / "panel-1/observer"
    prior = previous / "panel-1/observer"
    placements, sealed = assessed_placements(observer)
    base, base_sealed = assessed_placements(prior)
    if sealed is None or base_sealed is None or [item[1:] for item in placements] != [item[1:] for item in base]:
        raise ValueError("placement geometry changed")

    ranks = {}
    for rank in (0, 1):
        solo_step, solo_slot, _ = placements[0]
        sites = tuple(site for site in BLOCK_EIGHT if (
            observer / f"heldout-{site}-rank-{rank}-step-{solo_step:03}.json").is_file())
        if not REQUIRED <= set(sites):
            raise ValueError(f"rank {rank} missing boundaries: {sorted(REQUIRED - set(sites))}")
        reference = {site: fingerprint(observer, rank, solo_step, solo_slot, site) for site in sites}
        cases = []
        if checkpoint is not None:
            operands = grade_operands(observer, placements, rank, checkpoint)
        for (step, slot, rows), (base_step, base_slot, _) in zip(placements, base, strict=True):
            live = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            stock = read(prior / f"target-verifier-rank-{rank}-step-{base_step:03}.json")
            if live["hashes"]["target_logits"] != stock["hashes"]["target_logits"]:
                raise ValueError("passive capture changed frozen raw logits")
            if live["accepted_wire_hmac"] != stock["accepted_wire_hmac"]:
                raise ValueError("passive capture changed the accepted wire")
            for layer in range(9):
                site = f"exit.{layer:02d}.block"
                if fingerprint(observer, rank, step, slot, site) != fingerprint(prior, rank, base_step, base_slot, site):
                    raise ValueError(f"passive capture changed {site}")
            changes = {
                site: [46 + offset for offset, (left, right) in enumerate(zip(hashes, fingerprint(
                    observer, rank, step, slot, site), strict=True)) if left != right]
                for site, hashes in reference.items()
            }
            case = dict(step=step, slot=slot, rows=rows, changed_positions=changes,
                        first_observed_difference=next((site for site in sites if changes[site]), None))
            if checkpoint is not None:
                for site in sites:
                    if fingerprint(observer, rank, step, slot, site) != fingerprint(
                            prior, rank, base_step, base_slot, site):
                        raise ValueError(f"operand capture changed frozen {site}")
                case["operands"] = operands[len(cases)]
            cases.append(case)
        ranks[rank] = dict(unobserved_sites=[site for site in BLOCK_EIGHT if site not in sites], cases=cases)
    return dict(ranks=ranks, frozen_raw_logits_exact=True, observer_off_exact=True, restored_stream=restored)


def grade_operands(observer, placements, rank, checkpoint):
    import torch

    from assess_heldout_qsa7 import capture
    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
    from replay_qkvz_family import checkpoint_weight, sha

    torch.set_num_threads(2)
    weight = checkpoint_weight(checkpoint, rank, 8)
    weight_hash = sha(weight)
    baseline = None
    reports = []
    for step, slot, rows in placements:
        _, frame = capture(observer, rank, step, slot, rows, weight_hash, family="block8", kind="qkvz")
        inputs, stock = frame["input"], frame["stock"]
        for site, part in (("gdn8.qkv", stock[:, :4096]), ("gdn8.z", stock[:, 4096:])):
            if [sha(row) for row in part] != fingerprint(observer, rank, step, slot, site):
                raise ValueError(f"block-eight packed projection does not authenticate {site}")
        state = read(observer / f"dictionary-gdn8-state-rank-{rank}-step-{step:03}.json")
        if (state["rank"], state["step"], state["slot"]) != (rank, step, slot):
            raise ValueError("GDN state receipt has the wrong placement")
        if baseline is None:
            baseline = (inputs, stock, state)
            canonical, _ = certify_tiled_fp64_bf16_projection(inputs, weight)
        solo_input, solo_stock, solo_state = baseline
        if sha(inputs) != sha(solo_input):
            raise ValueError("projection arithmetic requires identical operands")
        reports.append(dict(
            weight_sha256=weight_hash, input_sha256=sha(inputs), canonical_sha256=sha(canonical),
            stock_sha256=sha(stock),
            stock_words_from_solo=(stock.view(torch.int16) != solo_stock.view(torch.int16)).sum(1).tolist(),
            stock_words_from_canonical=(stock.view(torch.int16) != canonical.view(torch.int16)).sum(1).tolist(),
            accepted_count_exact=state["accepted"] == solo_state["accepted"],
            history_exact=state["history_sha256"] == solo_state["history_sha256"],
            recurrent_exact=state["recurrent_sha256"] == solo_state["recurrent_sha256"],
            history_sha256=state["history_sha256"], recurrent_sha256=state["recurrent_sha256"],
        ))
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    print(json.dumps(assess(args.root, args.previous, args.checkpoint), indent=2))
