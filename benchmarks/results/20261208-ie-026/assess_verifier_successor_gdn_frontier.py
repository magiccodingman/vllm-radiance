"""Locate a successor GDN or QSA frontier against frozen replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_layer2 import state
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed, layer, last_exit=None, attention="gdn", *, required_sites=(), adjacent_prefixes=()):
    last_exit = layer if last_exit is None else last_exit
    if not 0 <= layer <= last_exit:
        raise ValueError("invalid frontier exit range")
    exits = [f"exit.{index:02d}.block" for index in range(last_exit + 1)]
    ranks = {}
    attention_family = "qsa" if attention == "qsa" else "gdn"
    prefixes = (f"layer{layer}.", f"{attention_family}{layer}.", f"successor.layer{layer}.", *adjacent_prefixes)
    stages = {
        "gdn": ("qkv", "conv", "recurrent", "z", "normalized", "out_local"),
        "gdn-boundary": ("out_local", "out_reduced"),
        "qsa": ("input", "raw-qkv", "effective-qkv", "selected", "main-query",
                "attention-result", "projection-input", "out_local", "out_reduced", "projection-output"),
    }[attention]
    expected = {f"{attention_family}{layer}.{name}" for name in stages}
    expected |= {f"layer{layer}.{name}" for name in ("attention_input", "attention_result", "mlp_input", "mlp_result")}
    expected.update(required_sites)
    for rank in (0, 1):
        arms, lineages, verifiers = [], [], []
        for run, control, step in ((solo, frozen_solo, 5), (mixed, frozen_mixed, 8)):
            observed, actual, ids = capture(run, rank, step)
            frozen, previous, stock_ids = capture(control, rank, step)
            core = {key: hashes for key, hashes in frozen.items() if not key.startswith("exit.")}
            packet_path = f"panel-3/observer/packet-rank-{rank}-step-{step:03}.json"
            packet, stock_packet = read(run, packet_path), read(control, packet_path)
            geometry = (
                "computed_tokens_host", "graph_mode", "logit_offsets", "padded_rows",
                "input_hmac", "proposal_hmac", "seed_hmac",
                "positions", "proposed_drafts", "query_starts", "real_rows", "successor_slot",
            )
            if any(packet[key] != stock_packet[key] for key in geometry):
                raise ValueError("frozen focal or peer geometry changed")
            if (ids != stock_ids or any(observed[key] != core[key] for key in observed.keys() & core.keys())
                    or any(actual["hashes"][key] != previous["hashes"][key] for key in ("hidden", "target_logits"))
                    or actual["emitted_token_sha256"] != previous["emitted_token_sha256"]):
                raise ValueError("frontier observation changed the frozen numerical replay")
            for index, key in enumerate(exits):
                if key not in observed or (index < layer and key not in frozen):
                    raise ValueError(f"missing measured or frozen predecessor exit {key}")
                if key in frozen and observed[key] != frozen[key]:
                    raise ValueError("measured decoder exit changed in the same arm")
            if any(not any(key.startswith(prefix) for key in observed) for prefix in adjacent_prefixes):
                raise ValueError("missing requested adjacent observer scope")
            if not expected.issubset(observed):
                raise ValueError(f"missing frontier sites {sorted(expected - observed.keys())}")
            arms.append({key: hashes for key, hashes in observed.items()
                         if key.startswith(prefixes) or key.startswith("exit.")})
            lineages.append(ids)
            verifiers.append(actual)
        if lineages[0] != lineages[1]:
            raise ValueError("focal input, proposal or seed differs across arms")
        delta = compare(*arms)
        if any(delta[key] for key in exits[:layer]):
            raise ValueError("a previously restored decoder exit differs")
        first_exit = next((index for index, key in enumerate(exits) if delta[key]), None)
        left, right = verifiers
        ranks[rank] = {
            "first_differing_decoder_exit": first_exit,
            "full_raw_logits_equal": left["hashes"]["target_logits"] == right["hashes"]["target_logits"],
            "emitted_tokens_equal": left["emitted_token_sha256"] == right["emitted_token_sha256"],
            "differing_device_positions": {key: rows for key, rows in delta.items()
                                           if key.startswith(prefixes) or key.startswith("exit.")},
        }
        if attention_family == "gdn":
            a, b = state(solo, rank, 5, layer=layer), state(mixed, rank, 8, layer=layer)
            ranks[rank]["incoming_state_equal"] = {key: a[key] == b[key] for key in (
                "accepted_tokens", "history_window", "convolution_sha256", "recurrent_sha256",
            )}
    for run, control in ((solo, frozen_solo), (mixed, frozen_mixed)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (run / rel).read_bytes() != (control / rel).read_bytes():
                    raise ValueError("frozen observer-off wire changed")
    restored = {name: read(run, "restored-stream.json") for name, run in (("solo", solo), ("mixed", mixed))}
    if not all(item["done"] and item["content_chunks"] and item["finish_events"] for item in restored.values()):
        raise ValueError("endpoint stream restoration evidence is missing")
    return {"layer": layer, "attention_trace": attention, "ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--last-exit", type=int)
    parser.add_argument("--attention", choices=("gdn", "gdn-boundary", "qsa"), default="gdn")
    parser.add_argument("--require-site", action="append", default=[])
    parser.add_argument("--also-prefix", action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed, args.layer, args.last_exit, args.attention), indent=2))
