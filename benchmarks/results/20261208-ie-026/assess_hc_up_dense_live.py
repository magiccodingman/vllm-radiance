"""Require no-op fidelity to frozen stock, then compare the isolated intervention."""

import argparse
import json
from pathlib import Path

from assess_grouped_wire import comparisons
from assess_qwen4_prefill_boundary import assess as assess_boundaries
from assess_attention_hc_up_intervention import read_lines
from assess_layer2_recurrence_state import compare_history
from hc_up_dense_live import guard_prefix
from hc_up_witness_words import LIVE_DIGEST, authenticated_words, classify


def sweeps(root, name, rank, size):
    lines = read_lines(root, f"{name}-rank-{rank}.jsonl")
    if len(lines) != size * 6:
        raise ValueError(f"incomplete {name} rank {rank}")
    chunks = [lines[i:i + size] for i in range(0, len(lines), size)]
    if any(any(r["rank"] != rank or r["rows"] != group[0]["rows"] for r in group) for group in chunks):
        raise ValueError("cross-rank or mixed sweep")
    return chunks


def streams(root, idx):
    return json.loads((root / ("solo" if idx < 3 else "grouped") / f"{idx%3}.json").read_bytes())


def reference_index(schedule, wave, rows):
    options = [i for i, shape in enumerate(schedule) if (wave < 3) == (i < 3) and rows == shape]
    if not options:
        raise ValueError("missing matched reference submission and geometry")
    return wave if wave in options else options[0]


def panel(root, frozen, heldout, mode):
    observations = root / "observations"
    guard_prefix(observations)
    assess_boundaries(observations, mixed=True, require_matched_rows=2292)
    out = []
    for rank in (0, 1):
        histories = {source: sweeps(source, "attention-family-layer2", rank, 11)
                     for source in (root, frozen, heldout)}
        decoders = {source: sweeps(source, "mixed-boundary", rank, 280) for source in histories}
        events = sorted(observations.glob(f"layer2-attention-dense-live-rank{rank}-*.json"))
        if len(events) != 6:
            raise ValueError("dense HC-up must account for all six submissions")
        if mode == "noop":
            prior = read_lines(heldout, f"hc-up-layer2-attention-unplanned-rank-{rank}.jsonl")
            if prior != [dict(rank=rank, rows=2168, start=4, status="stock-unplanned")]:
                raise ValueError("historical M2168 stock bypass is unverified")
        for wave, path in enumerate(events):
            event = json.loads(path.read_bytes())
            hist = histories[root][wave]
            rows = hist[0]["rows"]
            expected = "stock-bypass" if rows == 2168 else mode
            if (event["rank"], event["rows"], event["event"], event["mode"], event["status"], event["start"]) != (
                    rank, rows, wave, mode, expected, rows - 2164):
                raise ValueError("dense readback ownership or bypass mismatch")
            if expected == "stock-bypass":
                if event["packed_before"] != event["packed_after"]:
                    raise ValueError("held-out stock bypass changed output")
            elif (event["candidate"] != LIVE_DIGEST or len(event["witness_words"]) != 16
                  or event["focal_after"] != (LIVE_DIGEST if mode == "candidate" else event["stock"])
                  or (mode == "noop" and event["packed_before"] != event["packed_after"])):
                raise ValueError("dense readback differs from certified target or control")
            if rows != 2168:
                plan = (observations / f"hc-up-layer2-attention-plan-rank-{rank}.json").read_bytes()
                witnesses = authenticated_words(rank, plan)
                expected_words = classify(witnesses, [w["equal_stock_word"] for w in witnesses],
                                         [w["integer_dot_word"] for w in witnesses])
                if event["witness_words"] != expected_words:
                    raise ValueError("dense raw word receipts differ from integer CPU evidence")
            if rows == 2168:
                source = heldout
            else:
                source = frozen
            schedule = [s[0]["rows"] for s in histories[source]]
            ref_wave = reference_index(schedule, wave, rows)
            ref_hist = histories[source][ref_wave]
            if [e["stage"] for e in hist] != [e["stage"] for e in ref_hist] or hist[7]["stage"] != "combine-up":
                raise ValueError("layer-two attention operation sequence changed")
            if hist[:8] != ref_hist[:8]:
                raise ValueError("intervention changed a pre-projection stage or frozen stock gate")
            decoder = decoders[root][wave]
            baseline = decoders[source][ref_wave]
            prior_boundary = next(i for i,row in enumerate(decoder)
                                  if row["layer"] == 2 and row["stage"] == "attention-input")
            if baseline[:prior_boundary] != decoder[:prior_boundary]:
                raise ValueError("decoder divergence precedes dense gate")
            wire = streams(root, wave)
            old = streams(source, ref_wave)
            if (mode == "noop" or rows == 2168) and (hist != ref_hist or decoder != baseline or wire != old):
                raise ValueError("stock control or held-out bypass failed downstream fidelity")
            if "peer" in wire and wire["peer"] != old["peer"]:
                raise ValueError("dense intervention changed the peer response")
            downstream = {a["stage"]: len(compare_history(a, b, span=2164))
                          for a,b in zip(ref_hist[8:], hist[8:], strict=True)}
            cross_geometry = {a["stage"]: len(compare_history(a, b, span=2164))
                              for a,b in zip(histories[root][0][8:], hist[8:], strict=True)}
            first = next(((a["layer"], a["stage"]) for a,b in zip(decoder,baseline,strict=True)
                          if a["row_sha256"] != b["row_sha256"]), None)
            out.append(dict(rank=rank, wave=wave, rows=rows, status=expected,
                            downstream_changed_blocks=downstream, within_arm_vs_solo_blocks=cross_geometry,
                            first_decoder_sample_change=first,
                            focal_wire=comparisons([(old["focal"], wire["focal"])])[0],
                            focal_vs_solo=comparisons([(streams(root,0)["focal"], wire["focal"])])[0]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "heldout", "noop", "candidate"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    # Keep old grading failures visible, and recheck chronology from preserved evidence.
    for root in (args.frozen, args.heldout):
        assess_boundaries(root/"observations", mixed=True, require_matched_rows=2292)
    noop = panel(args.noop, args.frozen, args.heldout, "noop")
    trial = panel(args.candidate, args.noop, args.heldout, "candidate")
    print(json.dumps(dict(noop=noop, candidate=trial,
                          heldout_observed=any(e["rows"] == 2168 for e in trial)), indent=2))


if __name__ == "__main__":
    main()
