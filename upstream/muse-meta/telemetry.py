"""Sample R9700 clocks, link, power and temperature during one guarded run."""
from pathlib import Path
import json
import sys
import time

root = Path(sys.argv[1])
devices = [Path(f"/sys/class/drm/card{i}/device") for i in range(2)]
monitors = [next(d.glob("hwmon/hwmon*")) for d in devices]


def read(p):
    try:
        return p.read_text().strip()
    except OSError:
        return None


with (root / "clocks.jsonl").open("x") as f:
    for _ in range(6000):
        if "restore_begin" in (root / "session-timing.tsv").read_text():
            break
        cards = []
        for dev, mon in zip(devices, monitors):
            cards.append([read(mon / k) for k in ("freq1_input", "freq2_input",
                          "power1_average", "temp2_input")] +
                         [read(dev / k) for k in ("gpu_busy_percent", "current_link_speed",
                          "current_link_width", "pp_dpm_pcie")])
        print(json.dumps([time.monotonic(), cards]), file=f, flush=True)
        time.sleep(.25)
