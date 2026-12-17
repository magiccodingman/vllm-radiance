"""Compare live late-family substitution with the frozen causal run."""

import argparse
import hashlib
import json
from pathlib import Path


LATE_SITES = ((35, "qkv"), (37, "qkvz"), (38, "qkvz"), (39, "qkv"))
BLOCK29_SITES = ((28, "qkvz"), (29, "qkvz"), (30, "qkvz")) + LATE_SITES


REPACKED_SITES = BLOCK29_SITES + ((32, "qkvz"), (33, "qkvz"))


def assess(baseline, live, sites=LATE_SITES, *, repacked=False):
    if (live / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("resident gate or endpoint restoration failed")
    stream = json.loads((live / "restored-stream.json").read_text())
    if not stream["done"] or not stream["content_chunks"] or stream["finish_events"] != 1:
        raise ValueError("restored endpoint failed streamed generation")

    for wave in ("off-before", "off-after"):
        path = Path("panel-1") / f"{wave}-positions.json"
        if (baseline / path).read_bytes() != (live / path).read_bytes():
            raise ValueError(f"observer-off wire drift in {wave}")

    observer = Path("observer/panel-1")
    checks = []
    for rank in (0, 1):
        for step in (1, 7, 13, 19):
            path = observer / f"target-verifier-rank-{rank}-step-{step:03}.json"
            old, new = (json.loads((root / path).read_text()) for root in (baseline, live))
            for field in ("accepted_wire_hmac", "sampled_count", "rejected_count"):
                if old[field] != new[field]:
                    raise ValueError(f"{path} changed {field}")
            for field in ("hidden", "target_logits"):
                if old["hashes"][field] != new["hashes"][field]:
                    raise ValueError(f"{path} changed {field}")
            for layer, kind in sites:
                path = observer / f"dictionary-gdn{layer}-{kind}-apply-rank-{rank}-step-{step:03}.json"
                old, actual = (json.loads((root / path).read_text()) for root in (baseline, live))
                if repacked and actual.pop("shared_workspace") is not True:
                    raise ValueError(f"projection did not use shared workspace at {path}")
                if actual.pop("computed_from_live_operands") is not True or actual != old or not actual["peers_exact"]:
                    raise ValueError(f"live projection or placement receipt changed at {path}")
                prefix = live / observer / f"block{layer}-{kind}-rank{rank}"
                manifest = prefix.with_suffix(".manifest").read_bytes()
                if hashlib.sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text():
                    raise ValueError(f"projection operand manifest lost custody at {prefix}")
                checks.append(dict(layer=layer, kind=kind,
                                   input_sha256=json.loads(manifest)["input_sha256"],
                                   shared_workspace=repacked, **actual))
    return dict(run=live.name, baseline=baseline.name, restored_stream=stream,
                observer_off_exact=True, raw_logits_and_accepted_wire_exact=True,
                computed_projection_receipts=checks)



def assess_live_writer(baseline, live):
    observer = Path("observer/panel-1")

    def matched(name):
        path = observer / f"{name}.json"
        old, new = (json.loads((root / path).read_text()) for root in (baseline, live))
        if name.startswith("writer-gdn29-apply-") and new.pop("computed_from_live_operands") is not True:
            raise ValueError(f"writer did not use live operands at {path}")
        if old != new:
            raise ValueError(f"live writer or native consumer diverged at {path}")
        return new

    receipts = []
    for rank in (0, 1):
        for writer, reader in ((0, 1), (6, 7), (12, 13), (18, 19)):
            writer_suffix = f"rank-{rank}-step-{writer:03}"
            reader_suffix = f"rank-{rank}-step-{reader:03}"
            application = matched(f"writer-gdn29-apply-{writer_suffix}")
            if not application["peers_exact"] or application["positions"] != ([45] if rank == 0 else [44, 45]):
                raise ValueError("computed writer escaped its sealed positions")
            conv = matched(f"dictionary-gdn29-conv-writer-{writer_suffix}")
            recurrent = matched(f"dictionary-gdn29-writer-{writer_suffix}")
            state = matched(f"dictionary-gdn29-state-{reader_suffix}")
            for site in ("gdn29.conv", "gdn29.recurrent", "gdn29.out_reduced", "exit.29.block"):
                matched(f"heldout-{site}-{reader_suffix}")
            receipts.append(dict(**application, native_packed=conv["packed"],
                                 native_written_recurrent=[row["full"] for row in recurrent["written"]],
                                 consumed_history_sha256=state["history_sha256"],
                                 consumed_recurrent_sha256=state["recurrent_sha256"],
                                 reader_step=reader))
    return receipts


def compare_independent_history(report, previous):
    """Check transfer of operator arithmetic to a distinct natural verifier history."""
    live_inputs = {
        (case["rank"], f'{case["layer"]}.{case["kind"]}'): case["input_sha256"]
        for case in report["computed_projection_receipts"]
    }
    comparisons = []
    for rank, cases in previous["ranks"].items():
        family = cases["family"]
        if sorted((case["rows"], case["slot"]) for case in family) != [(4, 0), (4, 0), (8, 0), (8, 1)]:
            raise ValueError("independent history lost a required placement")
        for (device, site), live_input in live_inputs.items():
            if int(rank) != device:
                continue
            by_input = {}
            for arm in family:
                cell = arm["projections"][site]
                operand = cell["input_sha256"]
                if not cell["words"] or operand == live_input:
                    raise ValueError(f"invalid or reused independent operand for {rank}/{site}")
                output = by_input.setdefault(operand, cell["digest"])
                if cell["digest"] != output:
                    raise ValueError(f"same independent operand produces unequal output for {rank}/{site}")
            comparisons.append(dict(rank=device, site=site, distinct_inputs=len(by_input),
                                    placements=len(family)))
    if len(comparisons) != len(live_inputs):
        raise ValueError("independent history coverage is incomplete")
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("--block29", action="store_true")
    parser.add_argument("--writer", action="store_true")
    parser.add_argument("--repacked", action="store_true")
    parser.add_argument("--independent-history", type=Path)
    args = parser.parse_args()
    sites = BLOCK29_SITES if args.block29 or args.writer else LATE_SITES
    if args.repacked:
        sites = REPACKED_SITES
    report = assess(args.baseline, args.live, sites, repacked=args.repacked)
    if args.writer or args.repacked:
        report["computed_writer_receipts"] = assess_live_writer(args.baseline, args.live)
    if args.independent_history:
        report["independent_history_operator_comparison"] = compare_independent_history(
            report, json.loads(args.independent_history.read_text())
        )
    print(json.dumps(report, indent=2))
