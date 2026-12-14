"""Summarize a completed physical resident session with graded panel receipts."""

import argparse
import json
from pathlib import Path


def sampled_resources(root):
    directory = root / "resource-samples"
    gpu = {}
    for path in sorted(directory.glob("*.gpu.json")):
        rows = json.loads(path.read_text())["gpu_data"]
        for row in rows:
            gpu.setdefault(row["gpu"], []).append({
                "vram_mb": row["mem_usage"]["used_vram"]["value"],
                "gfx_activity_pct": row["usage"]["gfx_activity"]["value"],
            })
    host = [path.read_text().splitlines() for path in sorted(directory.glob("*.host"))]
    if len(host) < 2 or not gpu:
        return {}
    def counter(lines, name):
        return next(line.split() for line in lines if line.split()[0] == name)

    before, after = host[0], host[-1]
    cpu = [int(b) - int(a) for a, b in zip(counter(before, "cpu")[1:9],
                                            counter(after, "cpu")[1:9], strict=True)]
    disk_reads = {}
    for device in ("nvme0n1", "nvme1n1"):
        first, last = (next(line.split() for line in sample if device in line.split())
                       for sample in (before, after))
        disk_reads[device] = (int(last[5]) - int(first[5])) * 512
    return {
        "scope": "host-wide counters and per-GPU snapshots during the bracket sample window",
        "host_sample_count": len(host),
        "window_monotonic_s": [float(before[0].split()[0]), float(after[0].split()[0])],
        "host_cpu_busy_fraction": (sum(cpu) - cpu[3] - cpu[4]) / sum(cpu),
        "host_cpu_iowait_fraction": cpu[4] / sum(cpu),
        "device_wide_read_bytes": disk_reads,
        "swap_free_delta_kib": int(counter(after, "SwapFree:")[1]) - int(counter(before, "SwapFree:")[1]),
        "gpu": {
            index: {
                "sample_count": len(rows),
                "vram_mb_sample_max": max(row["vram_mb"] for row in rows),
                "gfx_activity_pct_sample_max": max(row["gfx_activity_pct"] for row in rows),
            } for index, rows in gpu.items()
        },
    }


def interactive_accounting(receipts, records, ready_ns):
    """Measure idle time from command receipts, independent of request stages."""
    if len(records) != len(receipts) * 5:
        raise ValueError("incomplete interactive timing records")
    previous = ready_ns
    rows = []
    for number, receipt in enumerate(receipts, start=1):
        transition = records[(number - 1) * 5]
        drain = records[number * 5 - 1]
        start = receipt["received_ns"]
        end = receipt["completed_ns"]
        if (receipt["panel"] != number or receipt["wire_gate"] != "exact"
                or receipt["status"] != "drained" or transition["panel"] != number
                or drain["panel"] != number
                or not previous <= start <= transition["start_ns"] <= drain["end_ns"] <= end):
            raise ValueError("interactive receipt does not match drained bracket")
        rows.append({
            "panel": number,
            "profile": receipt["profile"],
            "submission_idle_s": (start - previous) / 1e9,
            "admission_and_staging_s": (transition["start_ns"] - start) / 1e9,
            "bracket_and_transition_s": (drain["end_ns"] - transition["start_ns"]) / 1e9,
            "post_drain_receipt_s": (end - drain["end_ns"]) / 1e9,
        })
        previous = end
    return {
        "panels": rows,
        "submission_idle_total_s": sum(row["submission_idle_s"] for row in rows),
        "admission_and_staging_total_s": sum(row["admission_and_staging_s"] for row in rows),
    }


def resource_peaks_by_phase(path, marks):
    """Group sampled lower bounds on device peaks by the wrapper phases."""
    windows = {
        "startup": ("target_launch_begin", "resident_panels_begin"),
        "resident": ("resident_panels_begin", "resident_panels_end"),
        "teardown": ("resident_panels_end", "restore_begin"),
        "restoration": ("restore_begin", "restore_end"),
    }
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    output = {}
    for phase, (start, end) in windows.items():
        if start not in marks or end not in marks:
            continue
        rows = [row for row in samples if marks[start] <= row["monotonic_ns"] / 1e9 < marks[end]]
        if not rows:
            continue
        devices = set(rows[0]["gpu_bytes"])
        if any(set(row["gpu_bytes"]) != devices for row in rows):
            raise ValueError("sampled PCI identities changed")
        output[phase] = {
            "samples": len(rows),
            "available_host_memory_min_kib": min(row["meminfo_kib"]["MemAvailable"] for row in rows),
            "swap_free_min_kib": min(row["meminfo_kib"]["SwapFree"] for row in rows),
            "gpu_sample_max_bytes": {
                device: {
                    key: max(row["gpu_bytes"][device][key] for row in rows)
                    for key in ("vram_used", "gtt_used")
                }
                for device in sorted(devices)
            },
        }
    return output


def summarize(root, matches):
    if (root / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("resident session failed")
    stream = json.loads((root / "restored-stream.json").read_text())
    if not stream["done"] or stream["content_chunks"] < 1 or stream["finish_events"] != 1:
        raise ValueError("restoration inference stream did not complete")
    time = {
        name: float(value)
        for value, name in (line.split() for line in (root / "session-timing.tsv").read_text().splitlines())
    }
    records = [
        json.loads(line) for line in (root / "panel-timing.jsonl").read_text().splitlines()
    ]
    stages = ("transition", "off-before", "on", "off-after", "drain")
    sequence = [
        (number, stage)
        for number in range(1, len(matches) + 1) for stage in stages
    ]
    if [(row["panel"], row["stage"]) for row in records] != sequence:
        raise ValueError("resident panel stage sequence is incomplete or reordered")
    if any(not row["completed"] or row["start_ns"] >= row["end_ns"] for row in records):
        raise ValueError("resident session contains an incomplete stage")
    for number, match in enumerate(matches, start=1):
        if match["panel"] != f"panel-{number}" or not match["frozen_wires_exact"]:
            raise ValueError("resident session lacks exact frozen wire receipts")
    count = len(matches)
    receipt_paths = [root / f"panel-{number}/interactive-receipt.json"
                     for number in range(1, count + 1)]
    interactive = {}
    if any(path.exists() for path in receipt_paths):
        interactive = interactive_accounting(
            [json.loads(path.read_text()) for path in receipt_paths],
            records, int(time["resident_panels_begin"] * 1e9),
        )
    stages_with_duration = [
        {**row, "elapsed_s": (row["end_ns"] - row["start_ns"]) / 1e9} for row in records
    ]
    bracket = sum(row["elapsed_s"] for row in stages_with_duration if row["stage"] != "transition")
    samples = root / "resource-samples.jsonl"
    phase_resources = resource_peaks_by_phase(samples, time) if samples.exists() else {}
    start = time["old_stop_begin"]
    total = time["restore_end"] - start
    host = [line.split() for line in (root / "host-watch.tsv").read_text().splitlines()]
    return {
        "run": root.name,
        "whole_session_s": round(total, 2),
        "amortized_wall_s": round(total / count, 2),
        "amortized_lifecycle_excluding_brackets_s": round((total - bracket) / count, 2),
        "qualified_brackets_per_session_hour": round(count * 3600 / total, 2),
        "stage_offsets_s": {key: round(value - start, 2) for key, value in time.items()},
        "panel_stages": stages_with_duration,
        "matched_evidence": matches,
        "available_host_memory_min_kib": min(int(row[1]) for row in host),
        "memory_psi_full_avg10_max": max(float(row[2]) for row in host),
        "restored_inference_stream": stream,
        "sampled_resources": sampled_resources(root),
        **({"interactive_accounting": interactive} if interactive else {}),
        **({"sampled_resource_peaks_by_phase": phase_resources} if phase_resources else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("matches", nargs="+", type=Path)
    args = parser.parse_args()
    matches = [json.loads(path.read_text()) for path in args.matches]
    print(json.dumps(summarize(args.root, matches), indent=2))


if __name__ == "__main__":
    main()
