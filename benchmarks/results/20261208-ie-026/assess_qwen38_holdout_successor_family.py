"""Grade the held-out successor GDN cohort without treating changed operands as independent."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import STAGES, rows, selected_sites
from stage_qwen38_holdout_successor_family import LAYERS


def grade(root, serial, verifier, *, reuse_serial=False, reuse_verifier=False, layers=LAYERS, private_convolution=False):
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
    if reuse_verifier:
        require((verifier / "exit-status.txt").read_text().strip() == "0"
                and not (verifier / "watchdog-stop").exists(),
                "reused verifier did not exit cleanly")
    arms = (("control", serial, serial if reuse_serial else root),
            ("mtp", verifier, verifier if reuse_verifier else root))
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
        if private_convolution:
            from assess_qwen38_conv_arithmetic import capture_path, compare_operands, digest, load

            for site in results:
                layer = site["layer"]
                require(site["convolution_operands_exact"], "convolution operands changed")
                for role, frozen, captured in arms:
                    relative = Path("capture") / role / f"gdn{layer}-rank{rank}.jsonl"
                    require((captured / relative).read_bytes() == (frozen / relative).read_bytes(),
                            f"{role} layer {layer} frozen GDN trace changed on rank {rank}")
                serial_entry, serial_output = load(root, "control", rank, 12, layer=layer)
                verifier_entry, verifier_output = load(arms[1][2], "mtp", rank, 12, layer=layer)
                site["current_operand_exact"] = digest(serial_entry["current"]) == digest(verifier_entry["current"])
                if site["current_operand_exact"]:
                    site["private_convolution"] = compare_operands(
                        serial_entry, serial_output, verifier_entry, verifier_output, rank, 12,
                    )
                site["capture_hashes"] = {
                    role: sha256(capture_path(captured / "capture" / role, layer, rank, 12).read_bytes()).hexdigest()
                    for role, _, captured in arms
                }
        ranks.append(dict(rank=rank, layers=results))
    return dict(run=root.name, serial=serial.name, verifier=verifier.name,
                frozen_trace_exact=True, position=12,
                **({"reused_serial": True} if reuse_serial else {}),
                **({"reused_verifier": True} if reuse_verifier else {}),
                restored_stream=restored, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reuse-serial", action="store_true")
    parser.add_argument("--reuse-verifier", action="store_true")
    parser.add_argument("--private-convolution", action="store_true")
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
