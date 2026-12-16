"""Grade sealed HyperConnection corrections on the staged decoder tail."""

import argparse
import json
from pathlib import Path

from assess_successor_gdn_staged_holdout import verify_controls
from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_sparse_tail import GEOMETRY


def assess(solo, mixed, previous, frozen_solo, frozen_mixed, *, layer=21):
    streams = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(r["done"] and r["content_chunks"] and r["finish_events"] for r in streams.values()):
        raise ValueError("experimental endpoint restoration is unverified")
    branch, receipt_tag, site_prefix = {
        21: ("mlp", "mlp21", "layer21.hc_"),
        27: ("attn", "attn27", "layer27.attn_hc_"),
        31: ("attn", "attn31", "layer31.attn_hc_"),
    }[layer]
    position = 56 if layer == 31 else 53
    row = position - 53
    ref = read(previous / "reference", f"hc{layer}-independent.json")
    if (ref["layer"], ref["branch"]) != (layer, branch):
        raise ValueError("wrong HyperConnection reference")
    ranks = {}
    for rank in (0, 1):
        left = verify_controls(solo, frozen_solo, rank, 5, tail=True)
        old = verify_controls(previous, frozen_mixed, rank, 8, tail=True)
        right = verify_controls(mixed, frozen_mixed, rank, 8, tail=True)
        if any(right[0][f"exit.{prior:02d}.block"] != old[0][f"exit.{prior:02d}.block"]
               for prior in range(layer)):
            raise ValueError("a pre-intervention decoder exit changed")
        a, b, c = (root / "panel-3/observer" for root in (solo, previous, mixed))
        packet_file = f"packet-rank-{rank}-step-008.json"
        packet, old_packet = read(c, packet_file), read(b, packet_file)
        if any(packet[key] != old_packet[key] for key in GEOMETRY):
            raise ValueError("the candidate changed focal or peer scheduling")
        for path in b.glob(f"successor-gdn-staged-*-rank-{rank}.json"):
            baseline, after = read(b, path.name), read(c, path.name)
            if baseline["layer"] < layer or (branch == "mlp" and baseline["layer"] == layer):
                baseline.pop("prepared_gpu_ms")
                after.pop("prepared_gpu_ms")
                if baseline != after:
                    raise ValueError(f"upstream projection changed: {path.name}")
        for path in b.glob(f"successor-*-intervention-rank-{rank}.json"):
            if path.read_bytes() != (c / path.name).read_bytes():
                raise ValueError(f"an earlier sealed substitution changed: {path.name}")
        receipt = read(c, f"successor-hc-{receipt_tag}-intervention-rank-{rank}.json")
        sha = ref[f"reference_low_rank_at_position_{position}_sha256"]
        if receipt != {"rank": rank, "step": 8, "position": position,
                       "reference_sha256": sha, "other_words_exact": True}:
            raise ValueError("sealed substitution receipt differs")
        for site in (site_prefix + suffix for suffix in ("norm", "residual_out", "injection_out")):
            path = f"successor-tail-{site}-rank-{rank}.json"
            if read(c, path) != read(b, path):
                raise ValueError(f"the candidate changed {site}")
        down = f"successor-tail-{site_prefix}down-rank-{rank}.json"
        old_down, new_down, solo_down = (read(root, down)["sha256"] for root in (b, c, a))
        if (new_down != solo_down or old_down[:row] != new_down[:row]
                or old_down[row + 1:] != new_down[row + 1:] or new_down[row] != sha):
            raise ValueError("the low-rank result did not match the sealed reference")
        left_exit, old_exit, right_exit = (
            {k: v for k, v in arm[0].items() if k.startswith("exit.")} for arm in (left, old, right)
        )
        before = compare(left_exit, old_exit)
        after = compare(left_exit, right_exit)
        ranks[rank] = {
            "before": before, "after": after,
            "raw_logits_equal": left[1]["hashes"]["target_logits"] == right[1]["hashes"]["target_logits"],
            "emitted_tokens_equal": left[1]["emitted_token_sha256"] == right[1]["emitted_token_sha256"],
            "substitution": receipt,
        }
    return {"ranks": ranks, "restored_streams": streams}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("solo", "mixed", "previous", "frozen_solo", "frozen_mixed")
    for name in names:
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(21, 27, 31), default=21)
    args = parser.parse_args()
    print(json.dumps(assess(*(getattr(args, name) for name in names), layer=args.layer), indent=2))
