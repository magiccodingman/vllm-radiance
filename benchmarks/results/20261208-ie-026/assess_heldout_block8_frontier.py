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


def assess(root, previous, checkpoint=None, *, factorial=False, applied=False):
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
            if (not applied or rows == 4) and live["hashes"]["target_logits"] != stock["hashes"]["target_logits"]:
                raise ValueError("passive capture changed frozen raw logits")
            if live["accepted_wire_hmac"] != stock["accepted_wire_hmac"]:
                raise ValueError("passive capture changed the accepted wire")
            for layer in range(8 if applied and rows == 8 else 9):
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
            if checkpoint is not None or (factorial and not applied):
                for site in sites:
                    if fingerprint(observer, rank, step, slot, site) != fingerprint(
                            prior, rank, base_step, base_slot, site):
                        raise ValueError(f"operand capture changed frozen {site}")
            if checkpoint is not None:
                case["operands"] = operands[len(cases)]
            if applied:
                case["first_different_block_exit"] = next((
                    layer for layer in range(40)
                    if fingerprint(observer, rank, solo_step, solo_slot, f"exit.{layer:02d}.block")
                    != fingerprint(observer, rank, step, slot, f"exit.{layer:02d}.block")
                ), None)
                solo_logits = read(observer / f"target-verifier-rank-{rank}-step-{solo_step:03}.json")
                case["raw_logits_exact_to_solo"] = live["hashes"]["target_logits"] == solo_logits["hashes"]["target_logits"]
            cases.append(case)
        ranks[rank] = dict(unobserved_sites=[site for site in BLOCK_EIGHT if site not in sites], cases=cases)
    if factorial:
        for rank in ranks:
            grade_factorial(observer, prior, placements, base, rank, ranks[rank]["cases"], applied=applied)
    return dict(ranks=ranks, frozen_raw_logits_exact=None if applied else True, observer_off_exact=True, restored_stream=restored)


def grade_factorial(observer, prior, placements, base, rank, cases, *, applied=False):
    expected_arms = {"stock", "history", "recurrent", "both", "projection",
                     "projection_history", "projection_recurrent", "all"}
    solo_step, solo_slot, _ = placements[0]
    solo_output = fingerprint(observer, rank, solo_step, solo_slot, "gdn8.recurrent")
    for (step, slot, rows), (prior_step, _, _), case in zip(placements, base, cases, strict=True):
        fields = ("accepted", "history_sha256", "recurrent_sha256")
        current, frozen = [
            read(directory / f"dictionary-gdn8-state-rank-{rank}-step-{number:03}.json")
            for directory, number in ((observer, step), (prior, prior_step))
        ]
        if any(current[key] != frozen[key] for key in fields):
            raise ValueError("shadow replay changed the frozen incoming state")
        path = observer / f"dictionary-gdn8-factorial-rank-{rank}-step-{step:03}.json"
        if rows == 4:
            if path.exists():
                raise ValueError("factorial substitutions reached a solo arm")
            continue
        receipt = read(path)
        variants = receipt["variants"]
        observed_stock = fingerprint(prior, rank, prior_step, slot, "gdn8.recurrent") if applied else fingerprint(
            observer, rank, step, slot, "gdn8.recurrent")
        if ((receipt["rank"], receipt["step"], receipt["slot"]) != (rank, step, slot)
                or not receipt["stock_exact"] or not receipt["peers_exact"]
                or set(variants) != expected_arms or receipt["solo"]["output"] != solo_output
                or variants["stock"]["output"] != observed_stock):
            raise ValueError("factorial replay failed native stock or solo controls")
        if set(receipt["convolution_variants"]) != {"01", "10", "11"}:
            raise ValueError("factorial replay did not isolate convolution factors")
        case["factorial"] = {
            name: {kind: [46 + i for i, (a, b) in enumerate(zip(
                receipt["solo"][kind], variant[kind], strict=True)) if a != b]
                   for kind in ("output", "written")}
            for name, variant in variants.items()
        }
        solo_convolution = fingerprint(observer, rank, solo_step, solo_slot, "gdn8.conv")
        case["convolution_factorial"] = {
            name: [46 + i for i, (a, b) in enumerate(zip(solo_convolution, output, strict=True)) if a != b]
            for name, output in receipt["convolution_variants"].items()
        }
        case["stock_and_peer_exact"] = True
        if applied:
            application = read(observer / f"dictionary-gdn8-combined-rank-{rank}-step-{step:03}.json")
            expected = dict(rank=rank, step=step, slot=slot, peer_exact=True,
                            native_writes_preserved=True, output=solo_output)
            if application != expected or fingerprint(observer, rank, step, slot, "gdn8.recurrent") != solo_output:
                raise ValueError("combined application did not preserve peers and native writes")
            case["combined_application_exact"] = True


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
    cli.add_argument("--factorial", action="store_true")
    cli.add_argument("--apply", action="store_true")
    args = cli.parse_args()
    print(json.dumps(assess(args.root, args.previous, args.checkpoint, factorial=args.factorial or args.apply, applied=args.apply), indent=2))
