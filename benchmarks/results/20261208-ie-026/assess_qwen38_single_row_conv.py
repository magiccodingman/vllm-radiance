"""Compare the live single-row convolution intervention to both frozen paths."""
import argparse
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_gdn0 import rows
from assess_qwen38_native_verifier import load_steps


def inventory(root, mode, rank):
    frames = rows(root, mode, rank)
    layer_frames = read_frames(root, mode, rank)
    tokens = {}
    by_position = {}
    for step in load_steps(root, mode, rank):
        for value in step["rows"]:
            position, token = value["position"], value["token"]
            if position in tokens:
                # A rejected speculative lane can be retried on a different branch.
                continue
            tokens[position] = token
            if step["step"] not in frames:
                continue
            frame = frames[step["step"]]
            if position not in frame["positions"]:
                continue
            index = frame["positions"].index(position)
            by_position[position] = (
                value,
                {name: [plane[index] if plane is not None else None for plane in planes]
                 for name, planes in frame["rows"].items()},
                frame["states"],
                normalized_frame(layer_frames[step["step"]], position),
            )
    return tokens, by_position


def assess(stock, live, rank, *, combined=False, family=False):
    refs = {mode: inventory(stock, mode, rank) for mode in ("control", "mtp")}
    tokens, candidate = inventory(live, "control", rank)
    result = {}
    for pos in ((14,) if family else (14, 26)):
        value, observed, states, layers = candidate[pos]
        if not states.get("single_row_r4d_applied"):
            raise ValueError("candidate convolution did not run at the registered position")
        if combined and not states.get("single_row_r4d_recurrence_applied"):
            raise ValueError("combined recurrence did not run at the registered position")
        result[pos] = {}
        if family:
            actual = states.get("r4d_family_layers")
            if actual != [i for i in range(64) if (i + 1) % 4]:
                raise ValueError("marked step missed or misordered a required GDN layer")
            result[pos]["verified_family_layers"] = actual
        for mode, (history, cases) in refs.items():
            ref, stages, frozen_states, frozen_layers = cases[pos]
            if layers["layers"].keys() != frozen_layers["layers"].keys():
                raise ValueError("decoder layer inventory changed")
            unequal = [index for index, value in layers["layers"].items()
                       if value != frozen_layers["layers"][index]]
            shared = sorted(p for p in tokens.keys() & history.keys() if p <= pos)
            operands = ("input", "qkvz", "ba", "convolution_operands")
            if not shared or not all(name in stages and name in observed for name in operands):
                raise ValueError("matching trace lacks required operand custody")
            same_input = {name: observed[name] == stages[name] for name in operands}
            result[pos][mode] = {
                "first_unequal_decoder_layer": unequal[0] if unequal else None,
                "unequal_decoder_layer_count": len(unequal),
                "observed_history_rows": len(shared),
                "observed_history_exact": all(tokens[p] == history[p] for p in shared),
                "current_token_exact": value["token"] == ref["token"],
                "operands_exact": same_input,
                "stages_exact": {name: observed[name] == stages[name] for name in observed.keys() & stages.keys()},
                "recurrent_entry_exact": any(
                    set(arm["recurrent_slots"]) & set(states["native_serial"]["recurrent_slots"])
                    for arm in frozen_states.values()
                ),
                "full_logits_exact": value.get("logits_sha256") == ref.get("logits_sha256")
                    if "logits_sha256" in value and "logits_sha256" in ref else None,
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--family", action="store_true")
    args = parser.parse_args()
    print(json.dumps({rank: assess(args.stock, args.live, rank, combined=args.combined or args.family, family=args.family) for rank in (0, 1)},
                     indent=2))
