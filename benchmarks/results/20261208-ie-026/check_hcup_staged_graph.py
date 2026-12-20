"""Test static graph replay with replaced and restored synthetic inputs and bounded scratch."""

import json
import os
import sys
from pathlib import Path
from hashlib import sha256

import torch
from qwen_r9700_lab.hc_up_staged import prepare
from screen_hcup_bounded_center import (
    certified_tiles,
    host_guard,
    fingerprint,
    load_weight,
    WEIGHTS,
)


def main():
    host_guard()
    if (
        os.environ.get("ROCR_VISIBLE_DEVICES") != "GPU-ca82c516ee2fd33d"
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("GPU0 visibility mismatch")
    props = torch.cuda.get_device_properties(0)
    if (props.pci_domain_id, props.pci_bus_id, props.pci_device_id) != (0, 3, 0):
        raise ValueError("workstation BDF mismatch")
    torch.cuda.set_per_process_memory_fraction(0.025, 0)
    for site, rows, budget in (
        ("layer2-attention", 64, 32 << 20),
        ("layer2-mlp", 129, 12 << 20),
    ):
        host_guard()
        weight = load_weight(Path(sys.argv[1]), site)
        if fingerprint(weight) != WEIGHTS[site]:
            raise ValueError("weight digest mismatch")
        cases = [
            torch.randn(
                (rows, 256),
                dtype=torch.bfloat16,
                generator=torch.Generator().manual_seed(seed),
            )
            for seed in (265701, 265702)
        ]
        references = []
        for case in cases:
            digest = sha256()
            for _, words, _ in certified_tiles(
                case.view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()
            ):
                digest.update(words.tobytes())
            references.append(digest.hexdigest())
        x = cases[0].cuda()
        y = torch.empty((rows, 8192), dtype=x.dtype, device=x.device)
        gpu_weight = weight.cuda()
        run = prepare(
            gpu_weight,
            rows=rows,
            workspace_bytes=budget,
            backend="experimental-mhm-staged",
        )
        if site == "layer2-mlp" and (
            run.tile_rows >= rows or rows % run.tile_rows == 0
        ):
            raise AssertionError("missing partial final tile")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(x, y)
        torch.cuda.current_stream().wait_stream(stream)
        if fingerprint(y) != references[0]:
            raise AssertionError("eager differs from CPU")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(x, y)
        observed = []
        for i in (0, 1, 0):
            x.copy_(cases[i])
            y.fill_(float("nan"))
            graph.replay()
            observed.append(fingerprint(y))
            if observed[-1] != references[i]:
                raise AssertionError("restored graph differs from CPU")
        print(
            json.dumps(
                dict(
                    site=site,
                    rows=rows,
                    weight=WEIGHTS[site],
                    tile_rows=run.tile_rows,
                    workspace_bytes=run.workspace_bytes,
                    cases=references,
                    restored=observed,
                )
            ),
            flush=True,
        )
        del graph, run, gpu_weight


if __name__ == "__main__":
    main()
