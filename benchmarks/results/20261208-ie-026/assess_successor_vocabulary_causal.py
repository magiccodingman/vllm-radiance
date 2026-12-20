"""Verify the sealed vocabulary substitution against both frozen placements."""

import argparse
import json
from pathlib import Path

from assess_successor_gdn_staged_holdout import verify_controls
from assess_verifier_successor_hc_causal import compare, read


def assess(solo, mixed, original_solo, original_mixed, frozen_solo, frozen_mixed, *, live=False):
    arms = (("solo", solo, original_solo, frozen_solo, 5), ("mixed", mixed, original_mixed, frozen_mixed, 8))
    reference = read(original_mixed / "reference", "vocabulary-independent.json")
    restore = {name: read(root, "restored-stream.json") for name, root, *_ in arms}
    if not all(r["done"] and r["content_chunks"] and r["finish_events"] for r in restore.values()):
        raise ValueError("missing restore checks")
    ranks = {}
    for rank in (0, 1):
        records = {}
        for name, root, original, frozen, step in arms:
            after = verify_controls(root, frozen, rank, step, tail=True)
            before = verify_controls(original, frozen, rank, step, tail=True)
            if after[0] != before[0] or after[2] != before[2]:
                raise ValueError("vocabulary substitution changed upstream execution")
            p, q = (path / "panel-3/observer" for path in (root, original))
            for site in ("final.sample", "lm-head.hidden", "lm-head.local"):
                filename = f"successor-tail-{site}-rank-{rank}.json"
                if (p / filename).read_bytes() != (q / filename).read_bytes():
                    raise ValueError(f"the frozen pre-substitution {site} changed")
            for old in q.glob(f"successor-*-intervention-rank-{rank}.json"):
                if old.read_bytes() != (p / old.name).read_bytes():
                    raise ValueError("an earlier intervention changed")
            receipt = read(p, f"successor-vocabulary-intervention-rank-{rank}.json")
            metrics = receipt.pop("live_projection", None)
            if live:
                if (not metrics or metrics.get("max_tile_columns") != 6144
                        or not 0 < metrics.get("max_declared_tile_workspace_bytes", 0) <= 64 * 1024**2
                        or not metrics.get("project_and_copy_gpu_ms", 0) > 0
                        or not metrics.get("project_and_copy_wall_ms", 0) > 0):
                    raise ValueError("the staged vocabulary route did not report its bounded live execution")
            elif metrics is not None:
                raise ValueError("unexpected live vocabulary execution in sealed-row diagnostic")
            if receipt != {"rank": rank, "step": step, "placement": name,
                           "reference_sha256": reference["ranks"][str(rank)]["reference_sha256"],
                           "peer_logits_exact": True}:
                raise ValueError("vocabulary reference or peer logits failed authentication")
            if live:
                receipt["live_projection"] = metrics
            records[name] = (before, after, receipt)
        a, b = (records[name][1] for name in ("solo", "mixed"))
        ranks[rank] = {
            "decoder_exit_differences": {k: v for k, v in compare(a[0], b[0]).items()
                                         if k.startswith("exit.") and v},
            "raw_target_logits_before_equal": (
                records["solo"][0][1]["hashes"]["target_logits"] ==
                records["mixed"][0][1]["hashes"]["target_logits"]
            ),
            "raw_target_logits_after_equal": a[1]["hashes"]["target_logits"] == b[1]["hashes"]["target_logits"],
            "canonical_raw_target_logits_sha256": {name: record[1][1]["hashes"]["target_logits"]
                                                    for name, record in records.items()},
            "emitted_tokens_equal": a[1]["emitted_token_sha256"] == b[1]["emitted_token_sha256"],
            "receipts": {name: record[2] for name, record in records.items()},
        }
    return {"ranks": ranks, "restored_streams": restore}


def assess_next_wire(solo, mixed, frozen_solo, frozen_mixed, *, solo_step, mixed_step):
    """Grade a focal successor replay from retained panel artifacts."""
    if not __debug__:
        raise RuntimeError("Run the evidence grader with assertions enabled")
    report = {}
    for arm, trial, baseline, step, wave in (
        ("solo", solo, frozen_solo, solo_step, "solo_before"),
        ("mixed", mixed, frozen_mixed, mixed_step, "paired_first"),
    ):
        panel, frozen = (p / "panel-3" for p in (trial, baseline))
        observer, previous = (p / "observer" for p in (panel, frozen))
        for bracket in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                name = bracket + suffix
                assert (panel/name).read_bytes() == (frozen/name).read_bytes(), name
        current_wire, old_wire = [json.loads((p/"on-positions.json").read_text())[wave] for p in (panel, frozen)]
        assert current_wire["csharp-first-duplicate"] == old_wire["csharp-first-duplicate"]
        assert [r for r in current_wire["transaction-retry"] if r["query_position"] < 56] == [
            r for r in old_wire["transaction-retry"] if r["query_position"] < 56]
        stream = json.loads((trial/"restored-stream.json").read_text())
        assert all(stream[k] for k in ("done", "content_chunks", "finish_events"))
        guard = json.loads((observer/"next-wire-vocabulary.config").read_text())
        report[arm] = dict(ranks=[], restoration=True, focal_wire=next(
            row for row in current_wire["transaction-retry"] if row["query_position"] == 56))
        for rank in (0, 1):
            for pattern in (f"next-wire-*-causal*-rank-{rank}.json", f"next-wire-decoder-rank-{rank}.json"):
                for path in previous.glob(pattern):
                    assert path.read_bytes() == (observer/path.name).read_bytes(), path.name
            for path in previous.glob(f"target-verifier-rank-{rank}-*.json"):
                actual, old = [json.loads((p/path.name).read_text()) for p in (observer, previous)]
                if actual["step"] != step:
                    assert {k:v for k,v in actual.items() if k != "owner"} == {
                        k:v for k,v in old.items() if k != "owner"}, path.name
            name = f"packet-rank-{rank}-step-{step:03}.json"
            packet, old_packet = [json.loads((p/name).read_text()) for p in (observer, previous)]
            for key in ("computed_tokens_host", "query_starts", "logit_offsets", "positions", "input_hmac",
                        "proposal_hmac", "seed_hmac", "proposed_drafts", "real_rows", "padded_rows", "graph_mode",
                        "next_wire_slot"):
                assert packet[key] == old_packet[key], key
            name = f"target-verifier-rank-{rank}-step-{step:03}.json"
            actual, old = [json.loads((p/name).read_text()) for p in (observer, previous)]
            slot = packet["next_wire_slot"]
            assert actual["owner"] == packet["owners"][slot]
            assert actual["query_positions"] == old["query_positions"]
            assert actual["hashes"]["hidden"] == old["hashes"]["hidden"]
            assert actual["first_query_hashes"]["hidden"] == guard[str(rank)]["input_sha256"]
            receipt = json.loads((observer/f"next-wire-vocabulary-causal-rank-{rank}.json").read_text())
            assert (receipt["rank"], receipt["step"], receipt["position"]) == (rank, step, 56)
            assert receipt["peers_exact"] and receipt["reference_sha256"] == guard[str(rank)]["reference_sha256"]
            assert 0 < receipt["metrics"]["max_declared_tile_workspace_bytes"] <= 64 * 1024**2
            report[arm]["ranks"].append(dict(receipt=receipt, before=old["first_query_hashes"],
                                            after=actual["first_query_hashes"]))
    report["raw_logits_equal"] = all(a["after"]["target_logits"] == b["after"]["target_logits"]
                                      for a,b in zip(report["solo"]["ranks"],report["mixed"]["ranks"], strict=True))
    report["focal_wire_equal"] = report["solo"]["focal_wire"] == report["mixed"]["focal_wire"]
    for arm in ("solo", "mixed"):
        a, b = report[arm]["ranks"]
        if a["after"] != b["after"] or a["before"] != b["before"]:
            raise ValueError(f"TP ranks disagree on the gathered {arm} evidence")
    if report["solo"]["ranks"][0]["before"]["target_logits"] == report["mixed"]["ranks"][0]["before"]["target_logits"]:
        raise ValueError("Stock negative control did not contain a raw-logit mismatch")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("solo", "mixed", "original_solo", "original_mixed", "frozen_solo", "frozen_mixed")
    for name in names:
        parser.add_argument(name, type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--next-wire-steps", nargs=2, type=int, metavar=("SOLO", "MIXED"))
    args = parser.parse_args()
    if args.next_wire_steps:
        solo_step, mixed_step = args.next_wire_steps
        result = assess_next_wire(args.solo, args.mixed, args.original_solo, args.original_mixed,
                                  solo_step=solo_step, mixed_step=mixed_step)
    else:
        result = assess(*(getattr(args, name) for name in names), live=args.live)
    print(json.dumps(result, indent=2))
