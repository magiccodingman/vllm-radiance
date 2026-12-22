"""Summarize simultaneous vs staggered requests without treating hashes as quality."""
import json
import sys
from pathlib import Path


def compare(control, candidate):
    if (control["wave_inputs"][:len(candidate["wave_inputs"])] != candidate["wave_inputs"]
            or any(control[k] != candidate[k] for k in
                   ("run", "image", "source", "engine_sha256", "config"))
            or any(x["session_exit"] or not x["restored"] or not x["lane_finished"]
                   for x in (control, candidate))):
        raise ValueError("unmatched or incomplete comparison")

    def panel(lane):
        return [h for case in lane["mix"] for h in case["hashes"]]

    focal = []
    same = total = 0
    for a, b, n in zip(control["transitions"], candidate["transitions"], [0, 7, 31, 0], strict=True):
        for wave in (a, b):
            if wave["peers"] != n or len(wave["rows"]) != n+1:
                raise ValueError("incomplete staggered wave")
        for i, (x, y) in enumerate(zip(a["rows"], b["rows"], strict=True)):
            expected = 768 if i == 0 else (128 if i <= 3 else 64)
            for stream in (x, y):
                if (stream["row"] != i or stream["tokens"] != expected
                        or len(stream["hashes"]) != expected//32):
                    raise ValueError("unmatched staggered stream")
            same += x["hashes"] == y["hashes"]
            total += 1
        ref = control["transitions"][0]["rows"][0]["hashes"]
        cur = b["rows"][0]
        diff = next((j*32 for j, h in enumerate(cur["hashes"]) if h != ref[j]), None)
        focal.append([n, round(cur["elapsed"], 3), diff])
    chat = [row for wave in candidate["natural"] for row in wave["rows"]]
    return dict(lane=candidate["lane"], focal_peers_seconds_first_different_chunk=focal,
                staggered_equal=[same, total], natural_pass=sum(x["matched"] for x in chat),
                fixed_equal=sum(x == y for x, y in zip(panel(control), panel(candidate), strict=True)),
                trial_entries=sum("trial=1" in line for line in candidate["policy"]))


if __name__ == "__main__":
    lanes = [x for x in json.loads(Path(sys.argv[1]).read_text()) if "transitions" in x]
    control = next(x for x in lanes if x["lane"] == "a0")
    for lane in lanes:
        print(json.dumps(compare(control, lane)))
