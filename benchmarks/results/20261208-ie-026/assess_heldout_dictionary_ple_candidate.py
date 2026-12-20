"""Grade the sealed PLE replay after both block-zero interventions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_block1 import trace_block_one
from assess_heldout_dictionary_gdn import COALESCING_PLACEMENTS, PLACEMENTS
from assess_heldout_dictionary_gdn_candidate import assess as assess_gdn, fingerprint
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from replay_qsa3_qkv import digest


def assessed_placements(observer):
    manifest = observer / "dictionary-placement.manifest"
    if not manifest.is_file():
        return PLACEMENTS, None
    payload = manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != (observer / "dictionary-placement.seal").read_text():
        raise ValueError("sealed placement manifest failed authentication")
    expected = json.loads(payload)
    left, right = [read(observer / f"dictionary-placement-rank-{rank}.json") for rank in (0, 1)]
    actual = []
    for control, first, second in zip(expected, left, right, strict=True):
        step = first["step"]
        for rank, receipt in enumerate((first, second)):
            if receipt != dict(rank=rank, step=step, **control):
                raise ValueError("rank-local admission receipt disagrees with the sealed layout")
            packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
            for key in ("query_starts", "real_rows", "graph_mode", "positions", "input_hmac", "proposal_hmac", "seed_hmac"):
                if packet[key] != control[key]:
                    raise ValueError(f"selected packet violated sealed {key}")
        actual.append((step, control["slot"], control["real_rows"]))
    if (len(actual) != 4 or len(set(actual)) != 4 or actual != sorted(actual)
            or [entry["control_step"] for entry in expected] != [step for step, _, _ in PLACEMENTS]
            or [case[1:] for case in actual] != [case[1:] for case in PLACEMENTS]):
        raise ValueError("placement trace lost a solo or mixed orientation")
    return tuple(actual), [{"step": live[0], "control_step": control[0], "slot": live[1], "rows": live[2]}
                          for live, control in zip(actual, PLACEMENTS, strict=True)]


def assess(root, stock, gdn, hc, ple, frontier, *, coalescing=False, state_layer=0):
    observer = root / "panel-1/observer"
    first_position = 32 if coalescing else 46
    if coalescing:
        placements, receipt = COALESCING_PLACEMENTS, None
        prior_report = assess_gdn(root, stock, gdn, placements=placements, coalescing=True, state_layer=state_layer)
    else:
        from assess_heldout_dictionary_hc_candidate import assess as assess_hc

        placements, receipt = assessed_placements(observer)
        prior_report = assess_hc(root, stock, gdn, hc, placements=placements)
    report = trace_block_one(root, prior_report, placements=placements, first_position=first_position)
    if receipt is not None:
        report["sealed_placements"] = receipt
    baseline = read(ple)["ranks"]
    prior = read(frontier)["block_one"]
    for rank in (0, 1):
        reference = baseline[str(rank)]
        raw = (observer / f"ple1-rank-{rank}.raw").read_bytes()
        if len(raw) != 4 * 20480 or hashlib.sha256(raw).hexdigest() != reference["exact_sha256"]:
            raise ValueError("PLE reference rows failed authentication")
        exact_rows = [hashlib.sha256(raw[i:i + 20480]).hexdigest()
                      for i in range(0, len(raw), 20480)]
        frames = report["block_one"][rank]
        for layout, stock_case, frame, old in zip(placements, reference["cases"], frames, prior[str(rank)], strict=True):
            step, slot, rows = layout
            for site in ("layer1.carried_residual", "layer1.carried_block", "layer1.carried_injection",
                         "ple1.before", "ple1.embedding", "ple1.packed_kv"):
                if frame["fingerprints"][site] != old["fingerprints"][site]:
                    raise ValueError(f"PLE correction changed upstream stock evidence at {site}")
            _, operands = capture(observer, rank, *layout, reference["weight_sha256"], family="ple1", kind="kv")
            if digest(operands["input"]) != reference["input_sha256"] or digest(operands["stock"]) != stock_case["stock_sha256"]:
                raise ValueError("PLE candidate changed a stock operand or result")
            receipt = read(observer / f"dictionary-ple-causal-rank-{rank}-step-{step:03}.json")
            if receipt != dict(rank=rank, step=step, slot=slot, rows=rows, positions=list(range(first_position, first_position + 4)),
                               exact_sha256=reference["exact_sha256"], peers_exact=True,
                               effective_sha256=reference["exact_sha256"]):
                raise ValueError("PLE causal output differs from the independent certificate")
            effective = fingerprint(observer, rank, step, slot, "ple1.effective_kv")
            if effective != exact_rows:
                raise ValueError("effective PLE rows differ from the certified rows")
            frame["effective_kv"] = effective
    return report


def assess_partial(root, stock, ple, failure):
    if (root / "exit-status.txt").read_text().strip() != "1":
        raise ValueError("expected a failed resident panel")
    if "held-out event packet geometry differs from stock admission" not in failure.read_text():
        raise ValueError("the failure has no admission-guard receipt")
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("restored endpoint stream is missing")
    off = "panel-1/off-before-positions.json"
    if (root / off).read_bytes() != (stock / off).read_bytes():
        raise ValueError("observer-off control differs")
    observer = root / "panel-1/observer"
    report = dict(restored_stream=stream, observer_off_before_exact=True, panel_completed=False,
                  gate="held-out event packet geometry differs from stock admission", ranks={})
    baseline = read(ple)["ranks"]
    for rank in (0, 1):
        reference = baseline[str(rank)]
        raw = (observer / f"ple1-rank-{rank}.raw").read_bytes()
        if len(raw) != 4 * 20480 or hashlib.sha256(raw).hexdigest() != reference["exact_sha256"]:
            raise ValueError("partial PLE result has no matching independent reference")
        expected = [hashlib.sha256(raw[i:i + 20480]).hexdigest() for i in range(0, len(raw), 20480)]
        sites = ("exit.00.block", "ple1.before", "ple1.effective_kv", "ple1.gated", "ple1.conv_input",
                 "ple1.after", "layer1.attention_input", "layer1.attention_result", "exit.01.block", "exit.02.block")
        partial = []
        for step, slot, rows in PLACEMENTS[:2]:
            receipt = read(observer / f"dictionary-ple-causal-rank-{rank}-step-{step:03}.json")
            if receipt != dict(rank=rank, step=step, slot=slot, rows=rows, positions=[46, 47, 48, 49],
                               exact_sha256=reference["exact_sha256"], peers_exact=True,
                               effective_sha256=reference["exact_sha256"]):
                raise ValueError("partial PLE replay lost its peer or reference gate")
            measured = {site: fingerprint(observer, rank, step, slot, site) for site in sites}
            if measured["ple1.effective_kv"] != expected:
                raise ValueError("partial PLE deterministic output differed from the CPU reference")
            partial.append(measured)
        solo, mixed = partial
        report["ranks"][rank] = dict(steps=[1, 7], mixed_slot=0, verified_reference_sha256=reference["exact_sha256"],
                                    differing_positions={site: [46 + i for i, (a, b) in enumerate(
                                        zip(solo[site], mixed[site], strict=True)) if a != b] for site in sites})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "ple", "frontier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--partial-failure", type=Path)
    parser.add_argument("--coalescing", action="store_true",
                        help="Use the coalescing witness; pass - for hc")
    args = parser.parse_args()
    if args.coalescing and (args.hc != Path("-") or args.partial_failure):
        parser.error("coalescing requires the two-rank GDN control and a complete run")
    torch.set_num_threads(1)
    result = (assess_partial(args.root, args.stock, args.ple, args.partial_failure)
              if args.partial_failure else assess(args.root, args.stock, args.gdn, args.hc, args.ple, args.frontier,
                                                  coalescing=args.coalescing))
    print(json.dumps(result, indent=2))
