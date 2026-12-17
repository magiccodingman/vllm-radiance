"""Grade the thread-count treatment under fixed transport and resource limits."""

import json
from pathlib import Path
import re
import sys

from assess_a12_preparation_split import INNER_PHASES, assess


def assess_thread_pair(root, baseline):
    env = [(root / lane / "candidate.env").read_text() for lane in ("a1", "b1")]
    if (env[0].count('"disk_offload_threads":16') != 1
            or env[0].replace('"disk_offload_threads":16', '"disk_offload_threads":2') != env[1]
            or 'QWEN4_NCCL_P2P_DISABLE=0\n' not in env[0]
            or '"disk_offload_queue_depth":16' not in env[0]):
        raise ValueError("reader treatment changed other historical settings")
    # The stock peer archive has the unchanged transport and reader settings.
    report = assess(root, baseline, phases=INNER_PHASES, engram=True, queue=True, reader=True,
                    counters=True, archive_lane="b1")
    for lane, arm in report["arms"].items():
        threads = 16 if lane == "a1" else 2
        if arm["active_direct_readers"] != [f"io_uring, {threads} threads"]:
            raise ValueError(f"active reader does not match lane {lane}")
        source = root / lane
        compose = (source / "compose.yml").read_text()
        if not re.search(r"^    cpus: 4\.0$", compose, re.MULTILINE):
            raise ValueError("CPU quota differs from the control profile")
        route = (source / "server.log").read_text()
        if not re.search(r"NCCL INFO Channel [^\n]+ via P2P/IPC", route):
            raise ValueError("peer transport is unconfirmed")
        arm.update(reader_threads=threads, queue_depth_per_ring=16, container_cpus=4,
                   transport="P2P/IPC")
    for pair in report["pairs"]:
        for name in tuple(pair):
            if name.startswith("peer_minus_stock_"):
                pair[name.replace("peer_minus_stock_", "two_minus_sixteen_")] = pair.pop(name)
    report["thread_metrics"] = {}
    for lane, arm in report["arms"].items():
        waves = arm["waves"]
        partitions = [wave["engram_direct_reader_counter_partitions"] for wave in waves]
        report["thread_metrics"][str(arm["reader_threads"])] = dict(
            rounds=sum(part["throttled"]["rounds"] + part["unthrottled"]["rounds"] for part in partitions),
            throttled_rounds=sum(part["throttled"]["rounds"] for part in partitions),
            batches_over_10ms=sum(entry["reader_batches_over_10ms"] for part in partitions for entry in part.values()),
            reader_p95_ms=[wave["engram_direct_reader"]["batch_total_ms"]["p95"] for wave in waves],
            decode_tps=[wave["decode_tps"] for wave in waves],
            replay_median_ms=[wave["timing_ms"]["replay"] for wave in waves],
        )
    return report


if __name__ == "__main__":
    print(json.dumps(assess_thread_pair(*map(Path, sys.argv[1:])), indent=2))
