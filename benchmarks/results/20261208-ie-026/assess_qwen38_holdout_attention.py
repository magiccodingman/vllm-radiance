"""Grade the matched holdout attention shadow against frozen serving traces."""

import argparse
import json
from pathlib import Path

from assess_qwen38_committed_attention import STAGES, read_stage, require


def grade(root, control, verifier, *, layer=3):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded attention run failed")
    stream = json.loads((root / "restored-stream.json").read_text())
    require(stream["done"] and stream["content_chunks"] > 0 and stream["finish_events"] == 1,
            "experimental endpoint restoration failed")
    arms = (("control", control), ("mtp", verifier))
    fidelity = {}
    for mode, frozen in arms:
        fidelity[mode] = {
            "wire": (root / f"{mode}.json").read_bytes() == (frozen / f"{mode}.json").read_bytes()
        }
        for rank in (0, 1):
            for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl"):
                trace = Path("capture") / mode / name
                fidelity[mode][name] = (root / trace).read_bytes() == (frozen / trace).read_bytes()
    frozen_exact = all(all(arm.values()) for arm in fidelity.values())
    result = []
    for rank in (0, 1):
        a, b = (read_stage(root, mode, rank, start=12, layer=None if layer == 3 else layer) for mode, _ in arms)
        cells = {site: {key: a[site][key] == b[site][key] for key in ("inputs", "output")}
                 for site in STAGES}
        ac, bc = a["core"], b["core"]
        keys = ("length", "scales", "keys", "values")
        require(ac["cache"]["length"] == bc["cache"]["length"] == 13
                and tuple(ac["cache"]) == tuple(bc["cache"]) == keys,
                "wrong logical FP8 cache prefix")
        result.append({
            "rank": rank,
            "stages_exact": cells,
            "fp8_cache_exact": {key: ac["cache"][key] == bc["cache"][key] for key in keys},
            "paged_replay": {
                **({"serial_vs_stock_serial": ac["paged"] == ac["output"],
                    "serial_vs_verifier": ac["paged"] == bc["paged"]} if layer == 3 else {}),
                "verifier_vs_stock_verifier": bc["paged"] == bc["output"],
                "verifier_vs_stock_serial": bc["paged"] == ac["output"],
            },
        })
    return {"run": root.name, "control": control.name, "verifier": verifier.name,
            "frozen_trace_exact": frozen_exact, "fidelity": fidelity, "restored_stream": stream,
            "layer": layer, "position": 12, "ranks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(3, 7, 11), default=3)
    report = grade(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2))
    if not report["frozen_trace_exact"]:
        parser.exit(1, "frozen attention trace fidelity gate failed\n")
