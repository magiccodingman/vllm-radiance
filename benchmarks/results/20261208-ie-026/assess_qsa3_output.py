"""Check whether the row-parallel output boundary differs on equal operands."""
import argparse
import json
from pathlib import Path

import torch

from replay_qsa3_qkv import PACKED, differing, digest


def compare(captures):
    lanes = {}
    for rank in (0, 1):
        spans = [json.loads(line) for line in (captures / f"producer-spans-rank{rank}.jsonl").read_text().splitlines()]
        traces = [json.loads(line) for line in (captures / f"qsa3-attention-rank{rank}.jsonl").read_text().splitlines()]
        for m, span, trace in zip(PACKED, spans, traces, strict=True):
            frame = torch.load(captures / f"layer3-output-rank{rank}-m{m}.pt", map_location="cpu", weights_only=True)
            offsets = list(frame["offsets"])
            if (trace["rank"] != rank or span["rank"] != rank or trace["packed"] != m or span["packed"] != m
                    or frame["first"] != PACKED[m] or offsets != trace["offsets"]
                    or tuple(frame["activation"].shape) != (m, 2048) or frame["activation"].dtype != torch.bfloat16
                    or tuple(frame["result"].shape) != (len(offsets), 2048) or frame["result"].dtype != torch.bfloat16):
                raise ValueError("invalid output-projection captured descriptor")
            operand = frame["activation"][[PACKED[m] + i for i in offsets]]
            if [digest(row) for row in operand] != trace["stages"]["projection-input"]["rows"]:
                raise ValueError("output-projection operand does not bind the frozen observation")
            if [digest(row) for row in frame["result"]] != [span["spans"]["3:attention-output"][i] for i in offsets]:
                raise ValueError("output-projection result does not bind the frozen observation")
            lanes[rank,m] = offsets, operand, frame["result"]
    offsets = lanes[0,2718][0]
    if any(o != offsets for o,_,_ in lanes.values()):
        raise ValueError("captured rank or geometry offsets differ")
    for m in PACKED:
        if differing(lanes[0,m][2], lanes[1,m][2]):
            raise ValueError("post-collective rank outputs differ")
    witness = []
    for i, offset in enumerate(offsets):
        ins = [differing(lanes[rank,2718][1][i], lanes[rank,2725][1][i]) for rank in (0,1)]
        out = differing(lanes[0,2718][2][i], lanes[0,2725][2][i])
        if out and not any(ins):
            witness.append({"offset":offset, "different_output_words":out})
    return {"packed":list(PACKED),"ranks":[0,1],"post_collective_outputs_agree":True,
            "both_rank_exact_input_changed_output":witness}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(compare(args.captures), indent=2))
