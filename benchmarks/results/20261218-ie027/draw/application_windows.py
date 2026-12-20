"""Recover complete serial decode windows for two archived application tasks."""
from pathlib import Path
from statistics import median
import json
import re


def panel(path, order):
    rows = []
    finished = -1  # One smoke completion before the application client.
    tick = None
    for line in (path / "server.log").read_text().splitlines():
        if '"POST /v1/completions HTTP/1.1" 200 OK' in line:
            finished += 1
        m = re.search(r'Avg prompt throughput: ([\d.]+).*Avg generation throughput: ([\d.]+).*Running: (\d+).*Waiting: (\d+).*Finished: (\d+)', line)
        if m:
            tick = None
            prefill, rate, running, waiting, ended = map(float, m.groups())
            if (prefill, running, waiting, ended) == (0, 1, 0, 0) and 0 <= finished < len(order) and order[finished] in (3, 14):
                tick = dict(index=order[finished], output_tps=rate, shapes=[])
                rows.append(tick)
        if tick is None:
            continue
        spec = re.search(r'Drafted throughput: ([\d.]+).*Accepted: (\d+) tokens, Drafted: (\d+) tokens', line)
        if spec:
            tick.update(proposed_tps=float(spec[1]), accepted=int(spec[2]), proposed=int(spec[3]))
        shape = re.search(r'cuda_graph.py:.*?\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\w+)\s*\|\s*(\d+)', line)
        if shape:
            tick["shapes"].append([int(shape[1]), int(shape[2]), int(shape[3]), shape[4], int(shape[5])])
    if finished != len(order) or not rows:
        raise ValueError("unexpected task count")
    return rows


if __name__ == "__main__":
    report = {}
    for name, order in [('ie027-appresume-SkM6pYgS', range(20)),
                        ('ie027-boundary-UVElQczj', [19, 3, 14])]:
        rows = panel(Path(name) / 'draft', order)
        report[name] = {}
        for i in (3, 14):
            a = [r for r in rows if r['index'] == i]
            if not a or any(len(r['shapes']) != 1 or r['shapes'][0][:4] != [4, 4, 0, 'FULL']
                            or r['proposed'] != 3 * r['shapes'][0][-1] for r in a):
                raise ValueError("unmatched decode interval")
            report[name][i] = dict(
                median_output_tps=median(r['output_tps'] for r in a),
                median_proposed_tps=median(r['proposed_tps'] for r in a),
                acceptance=sum(r['accepted'] for r in a) / sum(r['proposed'] for r in a),
                windows=a)
    print(json.dumps(report, indent=2))
