"""Grade one fresh first-ON arm before admitting a repeat on another worker."""

import argparse
import json
from pathlib import Path

from assess_qwen38_position15 import verify, read


def assess(target, first, second=None):
    control = verify(target, "control")
    if (first / "capture/mtp/position15-enabled").exists():
        raise ValueError("first worker has a stale marker")
    observed = verify(first, "mtp", first_on=True)
    report = {"first": first.name, "first_state_and_wire_exact": True}
    if second is None:
        return report
    if first.resolve() == second.resolve() or first.parent.resolve() != second.parent.resolve():
        raise ValueError("two fresh workers on the same host required")
    if (second / "capture/mtp/position15-enabled").exists():
        raise ValueError("second worker has a stale marker")
    repeat = verify(second, "mtp", first_on=True)
    if observed != repeat:
        raise ValueError("second-row observations changed across fresh workers")
    for rank in (0, 1):
        for prefix in ("rank", "layers-rank", "gdn0-rank"):
            part = Path("capture/mtp") / f"{prefix}{rank}.jsonl"
            if read(first / part) != read(second / part):
                raise ValueError("full worker records differ across independent first requests")
    result = []
    for rank, (left, right) in enumerate(zip(control, observed, strict=True)):
        if left["embedding"] != right["embedding"] or left["gdn"].keys() - right["gdn"].keys() != {"convolution"} or right["gdn"].keys() - left["gdn"].keys():
            raise ValueError("target/candidate observable scope differs")
        result.append({
            "rank": rank,
            "target_only_observation": "convolution",
            "gdn_equal": {k: left["gdn"][k] == right["gdn"][k] for k in sorted(right["gdn"])},
            "unequal_decoder_layers": [i for i in range(64) if left["decoder"][i] != right["decoder"][i]],
        })
    return dict(report, second=second.name, target=target.name, position=15, ranks=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(assess(args.target, args.first, args.second), indent=2))
