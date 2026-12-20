"""Grade native-timed RCCL transport crossover without treating settings as dispatch evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from assess_a12_roctx_serving import graph_timings
from assess_stock_abba import ARMS, load_wave
from assess_stock_decode_clocks import DEVICES, server_phases


def transport_routes(text):
    return sorted({match[1].strip() for line in text.splitlines() if "NCCL INFO" in line
                   if (match := re.search(r"(Channel\s+\S+\s+:\s+[^ ]+ -> [^ ]+ via [A-Za-z0-9_/.-]+)", line))})


def assess(root):
    arms = {}
    for lane in ARMS:
        directory = root / lane
        if not (directory / "server.log").is_file():
            continue
        timings = graph_timings(directory, expected_groups=3)
        config = (directory / "candidate.env").read_bytes()
        routes = transport_routes((directory / "server.log").read_text())
        waves = []
        for index in (1, 2):
            path = directory / f"2048-c1-r{index}.json"
            row = load_wave(path)
            request, = json.loads(path.read_bytes())["requests"]
            samples = request["decode_clock_samples"]
            if not samples or any(sample["hz"].keys() != DEVICES for sample in samples):
                raise ValueError(f"incomplete decode clock coverage at {path}")
            row["decode_clock_sample_count"] = len(samples)
            row["median_decode_clocks_hz"] = {
                device: {clock: median(sample["hz"][device][clock] for sample in samples)
                         for clock in ("sclk", "mclk")}
                for device in sorted(DEVICES)
            }
            timings_for_wave = timings["waves"][index]
            row.update(server_phases=server_phases(directory, index), timing_ms=timings_for_wave)
            waves.append(row)
        arms[lane] = dict(p2p_disabled=lane.startswith("a"), environment_sha256=hashlib.sha256(config).hexdigest(),
                          channel_transport_lines=routes, server_log_sha256=timings["server_log_sha256"],
                          waves=waves)
    comparisons = {}
    if len(arms) == 4:
        keys = ("prompt_ids", "output_ids", "counters")
        for a, b in (("a1", "b1"), ("a2", "b2")):
            pairs = []
            for stock, peer in zip(arms[a]["waves"], arms[b]["waves"], strict=True):
                exact = {key: stock[key] == peer[key] for key in keys}
                exact["draft_rounds"] = stock["server_phases"]["draft_rounds"] == peer["server_phases"]["draft_rounds"]
                pairs.append(dict(exact=exact,
                                  peer_minus_stock_replay_ms=peer["timing_ms"]["replay"] - stock["timing_ms"]["replay"],
                                  peer_minus_stock_decode_tps=peer["decode_tps"] - stock["decode_tps"]))
            comparisons[f"{a}-{b}"] = pairs
    medians = {lane: dict(decode_tps=median(row["decode_tps"] for row in arm["waves"]),
                          graph_replay_ms=median(row["timing_ms"]["replay"] for row in arm["waves"]))
               for lane, arm in arms.items()}
    return dict(run=root.name, order=ARMS, arms=arms, medians=medians, pairs=comparisons,
                channel_transport_observed={label: any(route in line
                    for line in arms.get(label, {}).get("channel_transport_lines", ()))
                    for label, route in (("a1", "via SHM/"), ("b1", "via P2P/"),
                                         ("b2", "via P2P/"), ("a2", "via SHM/"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run), indent=2))
