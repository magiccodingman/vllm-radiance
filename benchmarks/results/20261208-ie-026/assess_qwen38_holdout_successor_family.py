"""Grade the held-out successor GDN cohort without treating changed operands as independent."""
import argparse
import json
from pathlib import Path

from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import STAGES, rows, selected_sites
from stage_qwen38_holdout_successor_family import LAYERS


def grade(root, serial, verifier):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded successor capture failed")
    restored = json.loads((root / "restored-stream.json").read_text())
    require(restored["done"] and restored["finish_events"] == 1 and restored["content_chunks"] > 0,
            "experimental endpoint restoration failed")
    arms = (("control", serial), ("mtp", verifier))
    ranks = []
    for rank in (0, 1):
        for role, frozen in arms:
            names = (Path(f"{role}.json"), Path(f"capture/{role}/rank{rank}.jsonl"),
                     Path(f"capture/{role}/layers-rank{rank}.jsonl"))
            require(all((root / name).read_bytes() == (frozen / name).read_bytes() for name in names),
                    f"{role} frozen trace changed on rank {rank}")
        layers = []
        for layer in LAYERS:
            serial_site, verifier_site = (
                selected_sites(rows(root, role, rank, layer=layer)[1], 12) for role, _ in arms
            )
            exact = {stage: serial_site[stage] == verifier_site[stage] for stage in STAGES}
            layers.append(dict(layer=layer, stages_exact=exact,
                               first_measured_unequal=next((stage for stage in STAGES if not exact[stage]), None),
                               convolution_operands_exact=(
                                   serial_site["convolution_operands"] == verifier_site["convolution_operands"]
                               )))
        ranks.append(dict(rank=rank, layers=layers))
    return dict(run=root.name, serial=serial.name, verifier=verifier.name,
                frozen_trace_exact=True, position=12, restored_stream=restored, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
