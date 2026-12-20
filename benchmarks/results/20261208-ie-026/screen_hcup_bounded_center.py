"""Workstation gfx1201 microbenchmark on synthetic rows and original HC-up weights."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from bf16_fused_exact_prefill import exact_cell
from bf16_certified_digit_pipeline import (
    pack_alloc,
    run_pack,
    sparse_exact,
    eval_certificate,
)
from bf16_digit_center import digit_center, gpu_dot
from hc_up_partitioned_shadow import WEIGHTS
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qwen4_attention_hc_up import load_weight, partitioned_hc_up
from selective_fp64_device import _adjacent, _direct_bf16


@triton.jit
def _screen(
    x,
    wt,
    xnorm,
    wnorm,
    y,
    ids,
    counter,
    m: tl.constexpr,
    n: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    grouped: tl.constexpr,
):
    mi = tl.program_id(0) * tm + tl.arange(0, tm)
    ni = tl.program_id(1) * tn + tl.arange(0, tn)
    kk = tl.arange(0, 16)
    center = tl.full((tm, tn), 0, tl.float64)
    for block in range(16 // grouped):
        part = tl.full((tm, tn), 0, tl.float32)
        for sub in tl.static_range(grouped):
            k = (block * grouped + sub) * 16 + kk
            a = tl.load(x + mi[:, None] * 256 + k[None, :], mi[:, None] < m, 0)
            b = tl.load(wt + k[:, None] * n + ni[None, :])
            part = tl.dot(a, b, part)
        center += part.to(tl.float64)
    # Twice the screened binary32 group error allowance, plus FP64
    # accumulation; correctness is independently checked on every result.
    radius = (
        tl.load(xnorm + mi, mi < m, 0)[:, None]
        * tl.load(wnorm + ni)[None, :]
        * (grouped * 16 * 2.0**-23 + 2.0**-43)
    )
    lo = _direct_bf16(_adjacent(center - radius, False)).to(tl.uint16, bitcast=True)
    hi = _direct_bf16(_adjacent(center + radius, True)).to(tl.uint16, bitcast=True)
    valid = mi[:, None] < m
    needs = tl.reshape((lo != hi) & valid, (tm * tn,)).to(tl.int32)
    count = tl.sum(needs, axis=0)
    pos = tl.cumsum(needs, axis=0) - 1
    base = tl.atomic_add(counter, count, sem="relaxed")
    cells = mi[:, None] * n + ni[None, :]
    tl.store(ids + base + tl.maximum(pos, 0), tl.reshape(cells, (tm * tn,)), needs != 0)
    tl.store(y + cells, lo, valid)


@triton.jit
def _fix(x, w, ids, counter, y, n: tl.constexpr, workers: tl.constexpr):
    count = tl.load(counter)
    for i in range(tl.program_id(0), count, workers):
        cell = tl.load(ids + i)
        value = exact_cell(x, w, cell, n, 256, True, True)
        tl.store(y + cell, value)


class Candidate:
    def __init__(self, w, rows):
        self.w = w
        self.wt = w.T.contiguous()
        self.wnorm = w.double().norm(dim=1)
        self.out = torch.empty((rows, len(w)), device=w.device, dtype=torch.bfloat16)
        self.ids = torch.empty(self.out.numel(), device=w.device, dtype=torch.int32)
        self.count = torch.zeros((), device=w.device, dtype=torch.int32)

    def center(self, x):
        rows, n = self.out.shape
        self.count.zero_()
        xn = x.double().norm(dim=1)
        _screen[(triton.cdiv(rows, 16), n // 64)](
            x,
            self.wt,
            xn,
            self.wnorm,
            self.out.view(torch.uint16),
            self.ids,
            self.count,
            rows,
            n,
            16,
            64,
            1,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def repair(self, x):
        workers = min(4096, self.out.numel())
        _fix[(workers,)](
            x.view(torch.int16),
            self.w.view(torch.int16),
            self.ids,
            self.count,
            self.out.view(torch.int16),
            len(self.w),
            workers,
            num_warps=4,
        )

    def __call__(self, x):
        self.center(x)
        self.repair(x)
        return self.out


class DigitCandidate:
    """Use MHM's fused integer epilogue at an explicit research-only HC descriptor."""

    def __init__(self, weight, rows):
        if tuple(weight.shape) != (8192, 256) or not 1 <= rows <= 2292:
            raise ValueError("experimental HC digit panel outside K256/N8192/row limit")
        self.w = weight
        self.wd, self.wmeta = pack_alloc(8192, 256, weight.device)
        self.xd, self.xmeta = pack_alloc(rows, 256, weight.device)
        self.out = torch.empty((rows, 8192), device=weight.device, dtype=torch.bfloat16)
        self.capacity = max(32, self.out.numel() // 16)
        self.ids = torch.empty(self.capacity, device=weight.device, dtype=torch.int32)
        self.count = torch.zeros((), device=weight.device, dtype=torch.int32)
        run_pack(weight, self.wd, self.wmeta)

    def center(self, x):
        m, n = self.out.shape
        self.count.zero_()
        run_pack(x, self.xd, self.xmeta)
        digit_center[(triton.cdiv(m, 32), n // 64)](
            self.xd,
            self.wd,
            self.out.view(torch.int16),
            m,
            n,
            256,
            32,
            64,
            128,
            am=self.xmeta,
            bm_meta=self.wmeta,
            indices=self.ids,
            count=self.count,
            capacity=self.capacity,
            fuse=True,
            num_warps=4,
            num_stages=1,
        )

    def repair(self, x):
        sparse_exact[(min(4096, self.capacity),)](
            x.view(torch.int16),
            self.w.view(torch.int16),
            self.out.view(torch.int16),
            self.ids,
            self.count,
            8192,
            256,
            self.capacity,
            True,
            True,
            num_warps=4,
        )

    def __call__(self, x):
        self.center(x)
        self.repair(x)
        return self.out


class StagedDigitCandidate(DigitCandidate):
    def __init__(self, weight, rows):
        super().__init__(weight, rows)
        self.integers = torch.empty(
            self.out.shape, device=weight.device, dtype=torch.int64
        )

    def center(self, x):
        n = len(self.w)
        self.count.zero_()
        run_pack(x, self.xd, self.xmeta)
        gpu_dot(self.xd, self.wd, self.integers, (32, 64), block_k=128)
        cells = self.out.numel()
        eval_certificate[(triton.cdiv(cells, 128),)](
            self.integers,
            self.xmeta,
            self.wmeta,
            self.out.view(torch.int16),
            self.ids,
            self.count,
            n,
            cells,
            self.capacity,
            128,
            0,
            num_warps=4,
        )


def fingerprint(value):
    return sha256(
        value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def host_guard():
    available = int(
        next(
            x.split()[1]
            for x in Path("/proc/meminfo").read_text().splitlines()
            if x.startswith("MemAvailable:")
        )
    )
    full = float(
        Path("/proc/pressure/memory")
        .read_text()
        .splitlines()[1]
        .split()[1]
        .split("=")[1]
    )
    fb = Path("/sys/class/drm/card1/device")
    free = int((fb / "mem_info_vram_total").read_text()) - int(
        (fb / "mem_info_vram_used").read_text()
    )
    if available < 16 * 1024**2 or full >= 3 or free < 8 * 1024**3:
        raise RuntimeError(
            f"workstation headroom guard: {available} KiB, PSI {full}, free VRAM {free}"
        )


def measure(calls):
    times = {key: [] for key in calls}
    for order in range(6):
        for key in list(calls) if order % 2 == 0 else reversed(calls):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            calls[key]()
            b.record()
            b.synchronize()
            times[key].append(a.elapsed_time(b))
    return times


def screen(checkpoint, site, m, backend):
    host_guard()
    weight = load_weight(checkpoint, site)
    if fingerprint(weight) != WEIGHTS[site]:
        raise ValueError("local weight differs from the pinned official checkpoint")
    wg = weight.cuda()
    x = torch.randn(
        (m, 256), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(265701)
    )
    device_x = x.cuda()
    target = sha256()
    repairs = 0
    for _, tile, count in certified_tiles(
        x.view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()
    ):
        target.update(tile.tobytes())
        repairs += count
    expected = target.hexdigest()
    baseline = partitioned_hc_up(weight, wg.device)
    candidate = {
        "mhm-staged": StagedDigitCandidate,
        "mhm-fused": DigitCandidate,
        "float-center": Candidate,
    }[backend](wg, m)
    actual = fingerprint(candidate(device_x))
    original = fingerprint(baseline(device_x, wg))
    calls = {
        "candidate": lambda: candidate(device_x),
        "baseline": lambda: baseline(device_x, wg),
        "stock_torch_linear": lambda: torch.nn.functional.linear(device_x, wg),
    }
    evidence = dict(
        backend=backend,
        site=site,
        rows=m,
        weight_sha256=fingerprint(weight),
        input_sha256=fingerprint(x),
        certified_sha256=expected,
        candidate_sha256=actual,
        baseline_sha256=original,
        certified_words=m * 8192,
        cpu_integer_fallbacks=repairs,
        candidate_integer_fallbacks=candidate.count.item(),
    )
    if actual == expected and original == expected:
        evidence["gpu_event_ms"] = measure(calls)
        candidate.center(device_x)
        evidence["stage_ms"] = measure(
            {
                "center": lambda: candidate.center(device_x),
                "repair": lambda: candidate.repair(device_x),
            }
        )
    print(json.dumps(evidence), flush=True)
    if actual != expected or original != expected:
        raise ValueError("dense panel mismatch")
    return evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument(
        "--backend",
        choices=("float-center", "mhm-fused", "mhm-staged"),
        default="float-center",
    )
    args = ap.parse_args()
    host_guard()
    if (
        os.getenv("ROCR_VISIBLE_DEVICES") != "GPU-ca82c516ee2fd33d"
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("one pinned workstation GPU required")
    dev = torch.cuda.get_device_properties(0)
    if (
        dev.pci_domain_id,
        dev.pci_bus_id,
        dev.pci_device_id,
        dev.gcnArchName.split(":")[0],
    ) != (0, 3, 0, "gfx1201"):
        raise ValueError("workstation physical device mismatch")
    torch.cuda.set_per_process_memory_fraction(0.025, 0)
    torch.set_num_threads(1)
    print(
        json.dumps(
            dict(
                device=str(dev),
                torch=torch.__version__,
                triton=triton.__version__,
                hip=torch.version.hip,
                seed=265701,
                pid=os.getpid(),
            )
        ),
        flush=True,
    )
    pilot = screen(args.checkpoint, "layer2-attention", 64, args.backend)
    if median(pilot["gpu_event_ms"]["candidate"]) > 1.5 * median(
        pilot["gpu_event_ms"]["baseline"]
    ):
        print(
            json.dumps({"stopped": "M64 candidate exceeded 1.5x screened backend"}),
            flush=True,
        )
        return
    for m, site in (
        (2164, "layer2-attention"),
        (2292, "layer2-attention"),
        (2164, "layer2-mlp"),
    ):
        panel = screen(args.checkpoint, site, m, args.backend)
        if median(panel["gpu_event_ms"]["candidate"]) >= median(
            panel["gpu_event_ms"]["baseline"]
        ):
            print(json.dumps({"stopped": "no measured speed gain"}), flush=True)
            break


if __name__ == "__main__":
    main()
