import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("--partial", action="store_true")
parser.add_argument("--exit-status", type=Path)
parser.add_argument("--require-wave-time", action="store_true")
args = parser.parse_args()
root = args.root
shape_samples = defaultdict(list)
markers = ["before"]
prompt_shapes = {8192: 16, 32512: 4, 65024: 2, 130048: 2}

def values(path):
    return {parts[0]: int(parts[1]) for parts in map(str.split, path.read_text().splitlines())}

def metric(path, prefix):
    return sum(float(line.split()[1]) for line in path.read_text().splitlines() if line.startswith(prefix + "{"))

def wave_order(path):
    match = re.fullmatch(r"pass-(\d+)-(\d+)-c(\d+)\.json", path.name)
    return (int(match[1]), int(match[2])) if match else (0, 0)

for path in sorted(root.glob("pass-*.json"), key=wave_order):
    parsed = re.fullmatch(r"pass-(\d+)-(\d+)-c(\d+)", path.stem)
    if not parsed or not path.with_suffix(".gpus.json").is_file():
        continue
    wave = json.loads(path.read_text())
    _, tokens, concurrency = map(int, parsed.groups())
    assert prompt_shapes[tokens] == concurrency == wave["concurrency"]
    assert wave["prompt_tokens_per_request"] == tokens and not wave["sampling_errors"]
    requests = wave["requests"]
    assert len({item["sample"] for item in requests}) == len(requests) == concurrency
    for item in requests:
        assert item["usage"]["prompt_tokens"] == tokens
        assert len(item["output_token_ids"]) == item["usage"]["completion_tokens"] > 0
        assert item["finish_reason"] in ("stop", "length")
        assert 0 < item["ttft_s"] <= item["total_s"]
    shape_samples[tokens].append(wave)
    markers.append(path.stem)

if not args.partial:
    assert (args.exit_status or root / "exit-status.txt").read_text().strip() == "0"
    elapsed = int((root / "elapsed-s.txt").read_text())
    assert elapsed >= 1200
    assert shape_samples.keys() == prompt_shapes.keys()
    assert len({len(waves) for waves in shape_samples.values()}) == 1
    markers.append("after")

def path(marker, extension):
    return root / f"{marker}.{extension}"

for marker in markers:
    events = values(path(marker, "memory.events"))
    assert events["oom"] == events["oom_kill"] == 0
    assert int(path(marker, "memory.swap.current").read_text()) == 0

hotspots = defaultdict(list)
for marker in markers:
    for row in json.loads(path(marker, "gpus.json").read_text())["gpu_data"]:
        hotspots[row["gpu"]].append(row["temperature"]["hotspot"]["value"])

def report(waves):
    requests = [req for wave in waves for req in wave["requests"]]
    ttft = sorted(req["ttft_s"] for req in requests)
    duration = [wave.get("wave_wall_seconds") for wave in waves]
    if args.require_wave_time:
        assert all(value is not None and value > 0 for value in duration)
    rates = [sum(r["usage"]["completion_tokens"] for r in wave["requests"]) / seconds
             for wave, seconds in zip(waves, duration, strict=True) if seconds]
    decode_rates = [
        (req["usage"]["completion_tokens"] - 1) / (req["total_s"] - req["ttft_s"])
        for req in requests
        if req["usage"]["completion_tokens"] > 1 and req["total_s"] > req["ttft_s"]
    ]
    storage_waves = [
        (wave["run_storage_read_bytes"], wave["run_storage_read_ops"], seconds)
        for wave, seconds in zip(waves, duration, strict=True)
        if seconds and "run_storage_read_bytes" in wave and "run_storage_read_ops" in wave
    ]
    assert all(bytes_read >= 0 and operations >= 0 for bytes_read, operations, _ in storage_waves)
    return {
        "median_host_nvme_read_mib_per_s": round(median(
            bytes_read / seconds / (1024 * 1024) for bytes_read, _, seconds in storage_waves
        ), 3) if storage_waves else None,
        "median_host_nvme_read_iops": round(median(
            operations / seconds for _, operations, seconds in storage_waves
        ), 3) if storage_waves else None,
        "median_request_decode_tokens_per_s": round(median(decode_rates), 3) if decode_rates else None,
        "request_decode_rate_samples": len(decode_rates),
        "median_wall_output_tokens_per_s": round(median(rates), 3) if rates else None,
        "waves": len(waves),
        "requests": len(requests),
        "median_ttft_s": round(median(ttft), 3),
        "p95_ttft_s": round(ttft[math.ceil(len(ttft) * 0.95) - 1], 3),
        "max_active": max(wave["peak_scheduler_running"] for wave in waves),
        "output_tokens": sum(req["usage"]["completion_tokens"] for req in requests),
    }

def speculation_by_shape(markers):
    metrics = {
        "drafts": "num_drafts_total",
        "draft_tokens": "num_draft_tokens_total",
        "accepted_tokens": "num_accepted_tokens_total",
        "verified_tokens": "num_verified_tokens_total",
    }
    totals = defaultdict(lambda: dict.fromkeys(metrics, 0.0))
    for before, after in zip(markers, markers[1:]):
        match = re.fullmatch(r"pass-(\d+)-(\d+)-c(\d+)", after)
        if not match:
            continue
        length = int(match[2])
        for label, suffix in metrics.items():
            name = "vllm:spec_decode_" + suffix
            change = metric(path(after, "prom"), name) - metric(path(before, "prom"), name)
            assert change >= 0, (after, label, change)
            totals[length][label] += change
    for values in totals.values():
        accepted = values["accepted_tokens"]
        verified = values["verified_tokens"]
        drafts = values["drafts"]
        assert verified >= accepted and drafts > 0 and verified > 0
        values["verified_acceptance_fraction"] = round(accepted / verified, 4)
        values["accepted_tokens_per_draft"] = round(accepted / drafts, 4)
    return dict(sorted(totals.items()))

summary = {
    "partial": args.partial,
    "cgroup_peak_gib": round(max(int(path(marker, "memory.peak").read_text()) for marker in markers) / 2**30, 3),
    "memory_limit_events": values(path(markers[-1], "memory.events"))["max"],
    "sampled_host_min_available_gib": round(min(values(path(marker, "host-memory"))["MemAvailable:"] for marker in markers) / 2**20, 3),
    "sampled_gpu_hotspot_max_c": {gpu: max(temps) for gpu, temps in hotspots.items()},
    "preemptions": metric(path(markers[-1], "prom"), "vllm:num_preemptions_total")
                    - metric(path("before", "prom"), "vllm:num_preemptions_total"),
    "shapes": {tokens: report(waves) for tokens, waves in sorted(shape_samples.items())},
    "speculation_by_prompt_tokens": speculation_by_shape(markers),
}
if not args.partial:
    summary["elapsed_s"] = elapsed
    assert summary["preemptions"] == 0
print(json.dumps(summary, indent=2))
