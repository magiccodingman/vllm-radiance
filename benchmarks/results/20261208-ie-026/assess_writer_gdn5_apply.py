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


def grade_stopped(root, control):
    """Grade only the completed prefix of an aborted causal run."""
    if int((root / "exit-status.txt").read_text()) == 0:
        raise ValueError("use the full grader for a completed run")
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("experimental endpoint did not recover streaming")
    if (root / "panel-1/off-before-positions.json").read_bytes() != (
            control / "panel-1/off-before-positions.json").read_bytes():
        raise ValueError("pre-probe observer-off failed its frozen control")
    observer, frozen = (path / "panel-1/observer" for path in (root, control))
    results = {}
    for rank in (0, 1):
        plan = read(observer / f"writer-gdn5-rank{rank}.manifest")
        arms = []
        for step in (0, 6):
            applied = read(observer / f"writer-gdn5-apply-rank-{rank}-step-{step:03}.json")
            if applied != dict(rank=rank, step=step, slot=0, positions=plan["positions"],
                               canonical_sha256=plan["canonical_sha256"], peers_exact=True):
                raise ValueError("completed writer prefix did not match the certified plan")
        for site in ("layer5.attention_input", "gdn5.qkv", "gdn5.conv", "gdn5.recurrent",
                     "writer.exit.05.block", "writer.exit.06.block", "qsa7.input", "writer.exit.07.block"):
            values = []
            for directory in (observer, frozen):
                for step in (0, 6):
                    path = directory / f"writer-frontier-{site}-rank-{rank}-step-{step:03}.json"
                    receipt = read(path)
                    if (receipt["rank"], receipt["step"], receipt["slot"], receipt["site"], receipt["positions"]) != (
                            rank, step, 0, site, [44, 45]):
                        raise ValueError("writer receipt changed placement or positions")
                    values.append(receipt["sha256"])
            mixed = values[1]
            arms.append(dict(site=site, mixed_from_live_solo=[
                44 + i for i, (a, b) in enumerate(zip(mixed, values[0], strict=True)) if a != b
            ], mixed_from_frozen_mixed=[
                44 + i for i, (a, b) in enumerate(zip(mixed, values[3], strict=True)) if a != b
            ]))
        if arms[0]["mixed_from_frozen_mixed"]:
            raise ValueError("writer intervention changed its own incoming operand")
        state = {}
        for layer in (5, 6):
            path = f"dictionary-gdn{layer}-state-rank-{rank}-step-{{step:03}}.json"
            actual = read(observer / path.format(step=7))
            solo = read(observer / path.format(step=1))
            previous = read(frozen / path.format(step=7))
            fields = ("accepted", "history_sha256", "recurrent_sha256")
            state[layer] = dict(from_live_solo={key: actual[key] == solo[key] for key in fields},
                                from_frozen_mixed={key: actual[key] == previous[key] for key in fields})
        results[rank] = dict(writer_prefix=arms, consumer_state=state)
    return dict(ranks=results, stopped_before_integrated_gate=True, restored_stream=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--stopped", action="store_true")
    args = parser.parse_args()
    print(json.dumps((grade_stopped if args.stopped else grade)(args.root, args.control), indent=2))
