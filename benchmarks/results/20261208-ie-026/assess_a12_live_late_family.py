"""Compare live late-family substitution with the frozen causal run."""

import json
import sys
from pathlib import Path


def assess(baseline, live):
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
            for layer, kind in ((35, "qkv"), (37, "qkvz"), (38, "qkvz"), (39, "qkv")):
                path = observer / f"dictionary-gdn{layer}-{kind}-apply-rank-{rank}-step-{step:03}.json"
                old, actual = (json.loads((root / path).read_text()) for root in (baseline, live))
                if actual.pop("computed_from_live_operands") is not True or actual != old or not actual["peers_exact"]:
                    raise ValueError(f"live projection or placement receipt changed at {path}")
                checks.append(dict(layer=layer, kind=kind, **actual))
    return dict(run=live.name, baseline=baseline.name, restored_stream=stream,
                observer_off_exact=True, raw_logits_and_accepted_wire_exact=True,
                computed_projection_receipts=checks)


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:])), indent=2))
