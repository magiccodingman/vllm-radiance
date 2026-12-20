"""Grade the causal effect of sealed exact low-rank HC-down substitution."""

import argparse
import json
from pathlib import Path

from assess_grouped_decoder_boundaries import HC_INTERNAL, HC_STAGES, read_wave
from assess_grouped_projection_operands import MODES, read_json
from qwen_r9700_lab.natural_telemetry import exact_native_id

REFERENCE = "41e937353dd09a55851f5f0ba2183302126a263fb2f976d5cd176f23cf96298e"
ORDER = [(layer, stage) for layer in range(4)
         for stage in ((*HC_STAGES[:5], *HC_INTERNAL, *HC_STAGES[5:]) if layer == 0 else HC_STAGES)]


def read_lines(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def assess(control, trial, *, order=ORDER):
    baseline = read_json(control, "grouped-serving")
    actual = read_json(trial, "grouped-serving")
    solo = read_json(trial, "solo-serving")
    baseline_solo = read_json(control, "solo-serving")
    if len(baseline) != 6 or len(actual) != 6:
        raise ValueError("both controls require the complete six-arm panel")
    serving = []
    for i, (old, new) in enumerate(zip(baseline, actual, strict=True)):
        mode, first = MODES[i % 3], i < 3
        if any((x["mode"], x["focal_first"]) != (mode, first) for x in (old, new)):
            raise ValueError("wire control order changed")
        if old["peer"] != new["peer"]:
            raise ValueError("reference substitution affected unmarked peer response")
        before = abs(old["focal"]["logprobs"]["token_logprobs"][0]
                     - baseline_solo[mode]["logprobs"]["token_logprobs"][0])
        after = abs(new["focal"]["logprobs"]["token_logprobs"][0]
                    - solo[mode]["logprobs"]["token_logprobs"][0])
        token_exact = new["focal"]["token_ids"] == solo[mode]["token_ids"]
        same_before = old["focal"]["token_ids"] == baseline_solo[mode]["token_ids"]
        serving.append(dict(mode=mode, offset=0 if first else 128, token_exact=token_exact,
                            full_wire_exact=new["focal"] == solo[mode],
                            same_token_logprob_delta_before=before if same_before else None,
                            same_token_logprob_delta_after=after if token_exact else None,
                            solo_tokens=solo[mode]["token_ids"],
                            grouped_tokens=new["focal"]["token_ids"]))
    pairs = []
    for rank in (0, 1):
        records = read_lines(trial / "capture" / f"heldout-hc-down-substitution-rank{rank}.jsonl")
        cases = [(100, 128, 0, mode) for mode in MODES] + [
            (i+1, 256, 0 if i < 3 else 128, MODES[i % 3]) for i in range(6)
        ]
        if len(records) != len(cases):
            raise ValueError(f"incomplete substitution receipts on rank {rank}")
        for sequence, rows, offset, mode in cases:
            owner = f"ie026-mhm-{mode}-{sequence}"
            matches = [record for record in records if exact_native_id(record["request"], owner)]
            if (len(matches) != 1 or
                    (matches[0]["rows"], matches[0]["offset"], matches[0]["reference_sha256"],
                     matches[0]["other_words_exact"]) != (rows, offset, REFERENCE, True)):
                raise ValueError(f"substitution receipt mismatch on rank {rank} for {owner}")
        waves = read_lines(trial / "capture" / f"heldout-boundary-rank{rank}.jsonl")
        if len(waves) != 3 * len(order):
            raise ValueError("missing or extra decoder trace stages")
        reference = read_wave(waves, rank, 100, 128, 0, order)
        for sequence, offset in ((2, 0), (5, 128)):
            grouped = read_wave(waves, rank, sequence, 256, offset, order)
            first = None
            for a, b in zip(reference, grouped, strict=True):
                if (a["dtype"], a["row_shape"]) != (b["dtype"], b["row_shape"]):
                    raise ValueError("boundary descriptor drift")
                if a["history"] != b["history"]:
                    first = dict(layer=a["layer"], stage=a["stage"])
                    break
            pairs.append(dict(rank=rank, offset=offset, first_difference=first))
    return dict(run=trial.name, control=control.name, peer_wires_exact=6,
                guarded_substitutions=18, serving=serving, boundary_pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.control, args.trial), indent=2))
