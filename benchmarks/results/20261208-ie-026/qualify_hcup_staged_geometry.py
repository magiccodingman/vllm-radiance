"""Measure prepared HC-up on frozen synthetic shapes, graph replay, and host/device transfers."""

import gc
import argparse
import json
import os
from hashlib import sha256
from functools import partial
from pathlib import Path
from time import perf_counter_ns
import torch
from qwen_r9700_lab.hc_up_staged import prepare
from screen_hcup_bounded_center import (
    certified_tiles,
    fingerprint,
    host_guard,
    load_weight,
    measure,
    partitioned_hc_up,
    WEIGHTS,
)


def placement():
    root = Path("/sys/class/kfd/kfd")
    records = {}
    for node in (root / "topology/nodes").iterdir():
        gpu = int((node / "gpu_id").read_text())
        if not gpu:
            continue
        fields = dict(
            line.split(maxsplit=1)
            for line in (node / "properties").read_text().splitlines()
        )
        loc = int(fields["location_id"])
        pci = f"{int(fields['domain']):04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7}"
        path = root / "proc" / str(os.getpid()) / f"vram_{gpu}"
        records[pci] = int(path.read_text()) if path.is_file() else None
    if (records.get("0000:03:00.0") or 0) < 16 * 1024**2:
        raise ValueError(f"no positive target GPU allocation proof: {records}")
    if any(
        (size or 0) > 1 << 20 for pci, size in records.items() if pci != "0000:03:00.0"
    ):
        raise ValueError(f"unexpected peer GPU VRAM use: {records}")
    return {"pid": os.getpid(), "vram_bytes_by_pci": records}


def check(site, rows, checkpoint):
    host_guard()
    w = load_weight(checkpoint, site)
    if fingerprint(w) != WEIGHTS[site]:
        raise ValueError("weight mismatch")
    cases = [
        torch.randn(
            (rows, 256),
            dtype=torch.bfloat16,
            generator=torch.Generator().manual_seed(seed),
        )
        for seed in (265701, 265702)
    ]
    refs = []
    for case in cases:
        checksum = sha256()
        for _, tile, _ in certified_tiles(
            case.view(torch.uint16).numpy(), w.view(torch.uint16).numpy()
        ):
            checksum.update(tile.tobytes())
        refs.append(checksum.hexdigest())
    archived = json.loads(
        Path(__file__)
        .with_name("a12-workstation-hcup-candidate-screen.json")
        .read_text()
    )
    control = next(
        c
        for run in archived["runs"]
        if run["backend"] == "mhm-staged"
        for c in run["cases"]
        if c["site"] == site and c["rows"] == rows
    )
    if refs[0] != control["certified_sha256"]:
        raise ValueError("archived oracle mismatch")
    wg = w.cuda()
    pin_input = cases[0].pin_memory()
    x = pin_input.cuda()
    y = torch.empty((rows, 8192), device=x.device, dtype=x.dtype)
    host_out = torch.empty(y.shape, dtype=x.dtype, pin_memory=True)
    base = partitioned_hc_up(w, x.device)
    report = {
        "site": site,
        "rows": rows,
        "weight_sha256": WEIGHTS[site],
        "input_sha256": [fingerprint(a) for a in cases],
        "cpu_sha256": refs,
        "plans": {},
    }
    for name, budget in (("full", 320 << 20), ("tiled", 48 << 20)):
        host_guard()
        run = prepare(
            wg, rows=rows, workspace_bytes=budget, backend="experimental-mhm-staged"
        )
        if (run.tile_rows == rows) != (name == "full"):
            raise ValueError("workspace admission mismatch")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(x, y)
        torch.cuda.current_stream().wait_stream(stream)
        if fingerprint(y) != refs[0] or fingerprint(base(x, wg)) != refs[0]:
            raise ValueError("eager mismatch")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(x, y)
        restored = []
        for index in (0, 1, 0):
            x.copy_(cases[index])
            y.fill_(float("nan"))
            graph.replay()
            restored.append(fingerprint(y))
            if restored[-1] != refs[index]:
                raise ValueError("restoration mismatch")
        ops = {
            "prepared_eager": partial(run, x, y),
            "prepared_graph": graph.replay,
            "original_eager": partial(base, x, wg),
        }
        ownership = placement()
        times = measure(ops)
        wall = {key: [] for key in ops}
        for rep in range(6):
            for key in list(ops) if rep % 2 == 0 else reversed(ops):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                x.copy_(pin_input, non_blocking=True)
                dest = ops[key]()
                host_out.copy_(
                    y if key == "prepared_graph" else dest, non_blocking=True
                )
                torch.cuda.synchronize()
                wall[key].append((perf_counter_ns() - start) / 1e6)
                if (
                    sha256(host_out.view(torch.uint16).numpy().tobytes()).hexdigest()
                    != refs[0]
                ):
                    raise ValueError("timed transfer output mismatch")
        report["plans"][name] = dict(
            tile_rows=run.tile_rows,
            workspace_payload=run.workspace_bytes,
            device_event_ms=times,
            host_transfer_wall_ms=wall,
            restored_sha256=restored,
            ownership=ownership,
        )
        del ops, graph, run, dest
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--held-out-only", action="store_true", help="Resume the single MLP panel."
    )
    args = parser.parse_args()
    host_guard()
    if (
        os.getenv("ROCR_VISIBLE_DEVICES") != "GPU-ca82c516ee2fd33d"
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("device visibility")
    p = torch.cuda.get_device_properties(0)
    if (
        p.pci_domain_id,
        p.pci_bus_id,
        p.pci_device_id,
        p.gcnArchName.split(":")[0],
    ) != (0, 3, 0, "gfx1201"):
        raise ValueError("device identity")
    torch.cuda.set_per_process_memory_fraction(0.025, 0)
    for site, rows in (
        ("layer2-attention", 2164),
        ("layer2-attention", 2292),
        ("layer2-mlp", 2164),
    ):
        if not args.held_out_only or site == "layer2-mlp":
            check(site, rows, args.checkpoint)
