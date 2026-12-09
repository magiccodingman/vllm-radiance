"""Compare the diagnostic primitive with independent native stock calls."""
import json
from pathlib import Path
from statistics import median


def screen(site, label, rank, matrix, linear, oracle):
    if label not in ("solo-trace", "mixed-oracle-trace"):
        return
    import torch
    from projection import project
    from replay_gemm import ROOT, digest

    if len(matrix) not in (1, 1418):
        raise ValueError("unexpected IE-017 frozen matrix")
    w = linear.weight[:256]
    before = digest(matrix)
    measured = project(matrix, w)
    expected = oracle.to(measured.device)
    focal = measured[0]
    critical = {str(i): bool(focal[i] == expected[i]) for i in (213, 236)}
    difference = lambda a, b: (a != b).nonzero().flatten().tolist()
    misses = difference(focal, expected)
    report = dict(site=site, label=label, rank=rank, shape=list(matrix.shape), critical=critical,
                  focal_misses=misses, stock_sha256=digest(expected), trial_sha256=digest(focal),
                  weight_sha256=digest(w), batch_sha256=before)
    admitted = not misses
    if admitted and len(matrix) == 1418:
        held = 1 if site == "layer4-attention" else len(matrix) - 1
        peer = linear(matrix[held:held+1])[0, :256]
        report["extra_row"] = held
        report["extra_misses"] = difference(measured[held], peer)
        order = torch.arange(len(matrix) - 1, -1, -1, device=matrix.device)
        perm = project(matrix.index_select(0, order), w)
        report["reverse_exact"] = torch.equal(perm, measured.index_select(0, order))
        report["prefix_exact"] = {str(m): torch.equal(project(matrix[:m], w), measured[:m])
                                  for m in (1, 2, 31, 32, 33)}
        zero = matrix[:1].clone().zero_()
        report["zero_exact"] = bool(torch.count_nonzero(project(zero, w)) == 0)
        admitted = (not report["extra_misses"] and report["reverse_exact"]
                    and all(report["prefix_exact"].values()) and report["zero_exact"])
    report["input_unchanged"] = digest(matrix) == before
    admitted &= report["input_unchanged"]
    report["passed"] = admitted

    def time(fn):
        f = fn()
        del f
        torch.cuda.synchronize(matrix.device)
        samples = []
        for _ in range(7):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            result = fn()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b))
        return {"samples_ms": samples, "median_ms": median(samples)}

    if admitted:
        report["native_merged"] = time(lambda: linear(matrix))
        report["stock_slice"] = time(lambda: torch.nn.functional.linear(matrix, w))
        report["candidate"] = time(lambda: project(matrix, w))
    path = Path(ROOT) / f"ie017-{site}-{label}-rank{rank}.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2)
    flag = torch.tensor(int(admitted), device=matrix.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    if not int(flag):
        raise ValueError(f"IE-017 stock-order exact gate missed at {site}")
