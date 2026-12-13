"""Grade the held-out successor GDN cohort without treating changed operands as independent."""
import argparse
import json
from pathlib import Path

from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import STAGES, rows, selected_sites
from stage_qwen38_holdout_successor_family import LAYERS


def grade(root, serial, verifier, *, reuse_serial=False, layers=LAYERS):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded successor capture failed")
    restored = json.loads((root / "restored-stream.json").read_text())
    require(restored["done"] and restored["finish_events"] == 1 and restored["content_chunks"] > 0,
            "experimental endpoint restoration failed")
    if reuse_serial:
        serial_grade = json.loads((serial / "joint-grade.json").read_text())
        require(serial_grade["run"] == serial.name and serial_grade["joint_recurrence_verified"]
                and serial_grade["restored_stream"]["done"]
                and [row["rank"] for row in serial_grade["ranks"]] == [0, 1]
                and all(row["first_unequal_decoder_layer"] == layers[0]
                        for row in serial_grade["ranks"]),
                "reused serial trace does not establish the successor boundary")
    arms = (("control", serial, serial if reuse_serial else root), ("mtp", verifier, root))
    ranks = []
    for rank in (0, 1):
        for role, frozen, captured in arms:
            names = (Path(f"{role}.json"), Path(f"capture/{role}/rank{rank}.jsonl"),
                     Path(f"capture/{role}/layers-rank{rank}.jsonl"))
            require(all((captured / name).read_bytes() == (frozen / name).read_bytes() for name in names),
                    f"{role} frozen trace changed on rank {rank}")
        results = []
        for layer in layers:
            serial_site, verifier_site = (
                selected_sites(rows(captured, role, rank, layer=layer)[1], 12)
                for role, _, captured in arms
            )
            exact = {stage: serial_site[stage] == verifier_site[stage] for stage in STAGES}
            results.append(dict(layer=layer, stages_exact=exact,
                               first_measured_unequal=next((stage for stage in STAGES if not exact[stage]), None),
                               convolution_operands_exact=(
                                   serial_site["convolution_operands"] == verifier_site["convolution_operands"]
                               )))
        ranks.append(dict(rank=rank, layers=results))
    return dict(run=root.name, serial=serial.name, verifier=verifier.name,
                frozen_trace_exact=True, position=12,
                **({"reused_serial": True} if reuse_serial else {}),
                restored_stream=restored, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reuse-serial", action="store_true")
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
