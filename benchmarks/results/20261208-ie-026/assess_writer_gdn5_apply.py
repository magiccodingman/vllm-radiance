"""Grade the sealed GDN5 writer intervention and its downstream boundaries."""

import argparse
import json
from pathlib import Path

from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read


def grade(root, control):
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("experimental endpoint did not recover streaming")
    for wave in ("off-before", "off-after"):
        path = f"panel-1/{wave}-positions.json"
        if (root / path).read_bytes() != (control / path).read_bytes():
            raise ValueError("sealed writer application changed observer-off responses")
    observer = root / "panel-1/observer"
    frozen = control / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    baseline, _ = assessed_placements(frozen)
    results = {}
    for rank in (0, 1):
        manifest = read(observer / f"writer-gdn5-rank{rank}.manifest")
        solo_step, solo_slot, _ = placements[0]
        records = []
        for (step, slot, rows), (base_step, base_slot, base_rows) in zip(placements, baseline, strict=True):
            if (rows, slot) != (base_rows, base_slot):
                raise ValueError("writer application left the matched placement")
            writer_step = step - 1
            receipt = read(observer / f"writer-gdn5-apply-rank-{rank}-step-{writer_step:03}.json")
            if receipt != dict(rank=rank, step=writer_step, slot=slot, positions=manifest["positions"],
                               canonical_sha256=manifest["canonical_sha256"], peers_exact=True):
                raise ValueError("writer application differs from its certified plan")
            boundaries = {
                "writer_input": "layer5.attention_input",
                "writer_qkv": "gdn5.qkv",
                "writer_convolution": "gdn5.conv",
                "writer_recurrence": "gdn5.recurrent",
                "writer_block5_exit": "writer.exit.05.block",
                "writer_qsa7_input": "qsa7.input",
                "writer_block7_exit": "writer.exit.07.block",
            }
            writer_changes = {}
            for name, site in boundaries.items():
                receipt_path = f"writer-frontier-{site}-rank-{rank}-step-{{step:03}}.json"
                previous = read(frozen / receipt_path.format(step=base_step - 1))
                active = read(observer / receipt_path.format(step=writer_step))
                solo = read(observer / receipt_path.format(step=solo_step - 1))
                if any(item["positions"] != [44, 45] or item["site"] != site for item in (previous, active, solo)):
                    raise ValueError("writer boundary receipt changed geometry")
                writer_changes[name] = dict(
                    from_frozen=[44 + i for i, (a, b) in enumerate(zip(
                        active["sha256"], previous["sha256"], strict=True)) if a != b],
                    from_solo=[44 + i for i, (a, b) in enumerate(zip(
                        active["sha256"], solo["sha256"], strict=True)) if a != b],
                )
            if writer_changes["writer_input"]["from_frozen"]:
                raise ValueError("intervention changed its own pre-projection operands")
            first_exit = next((layer for layer in range(40)
                               if fingerprint(observer, rank, step, slot, f"exit.{layer:02d}.block")
                               != fingerprint(observer, rank, solo_step, solo_slot, f"exit.{layer:02d}.block")), None)
            live = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            prior = read(frozen / f"target-verifier-rank-{rank}-step-{base_step:03}.json")
            solo = read(observer / f"target-verifier-rank-{rank}-step-{solo_step:03}.json")
            records.append(dict(step=step, slot=slot, rows=rows, writer_changes=writer_changes,
                                first_different_consumer_exit=first_exit,
                                accepted_wire_unchanged=live["accepted_wire_hmac"] == prior["accepted_wire_hmac"],
                                raw_logits_exact_to_solo=live["hashes"]["target_logits"] == solo["hashes"]["target_logits"]))
        results[rank] = records
    return dict(ranks=results, observer_off_exact=True, restored_stream=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.root, args.control), indent=2))
