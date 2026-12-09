"""Compare pinned algorithms and exact-geometry splitting on frozen peers."""

import argparse
import ctypes as c
import json
from pathlib import Path
from time import perf_counter

from .diagnostic_contract import DiagnosticError
from .frozen_projection_replay import fingerprint, load_capture
from .linear_policy_evidence import fp64_bf16_reference, warm_gpu_median_ms


def replay(library, target, verifier, receipt, algorithm):
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as stock

    native = c.CDLL(str(library)).ie009_pin
    native.argtypes = [c.c_int] * 3 + [c.c_char_p, c.c_int] + [c.c_void_p] * 4 + [
        c.POINTER(c.c_int), c.POINTER(c.c_size_t), c.POINTER(c.c_int)]
    native.restype = c.c_int
    a, b = (load_capture(path)["qkv"] for path in (target, verifier))
    x, y, w = a["input"].cuda(), b["input"].cuda(), a["weight"].cuda()
    if (x.shape, y.shape, w.shape) != ((1418, 2048), (2834, 2048), (4608, 2048)):
        raise DiagnosticError("unexpected frozen QKV descriptors")
    if not (torch.equal(a["weight"], b["weight"]) and torch.equal(x[a["row"]], y[b["row"]])):
        raise DiagnosticError("owner input or weight is not matched")
    i,j = a["row"],b["row"]
    rec = json.loads(receipt.read_text())
    symbols = [r["kernel"].removesuffix(".kd") for r in rec["evidence"]]

    def explicit(rows, symbol, select=-1, execute=True):
        output = torch.empty((len(rows), len(w)), dtype=rows.dtype, device=rows.device) if execute else None
        algo, workspace, version = c.c_int(-1), c.c_size_t(), c.c_int()
        elapsed = perf_counter()
        status = native(len(rows), len(w), w.shape[1], symbol.encode(), select, rows.data_ptr(),
                        w.data_ptr(), output.data_ptr() if output is not None else None,
                        torch.cuda.current_stream().cuda_stream, c.byref(algo), c.byref(workspace), c.byref(version))
        return output if status == 0 else None, {
            "status":status,"algorithm_id":algo.value,"workspace_bytes":workspace.value,
            "hipblaslt_version":version.value,"call_host_ms":(perf_counter()-elapsed)*1000,
        }

    full_target = stock(x,w)
    baseline_a, baseline_b = full_target[i].clone(), stock(y,w)[j].clone()
    rank = int(target.stem.rsplit("-", 1)[1])
    observed = json.loads(receipt.with_name("frozen-projections.json").read_text())
    expected = observed["ranks"][rank]["qkv"]["native_sha256"]
    if [fingerprint(baseline_a), fingerprint(baseline_b)] != expected:
        raise DiagnosticError("stock did not reproduce profiled QKV rows")
    chosen, first = explicit(x,symbols[0], select=algorithm)
    other, second = explicit(y,symbols[1])
    pin, candidate = (explicit(y,symbols[0], select=first["algorithm_id"])
                      if first["status"] == 0 else (None, {"status":"target_not_admitted"}))
    _, negative = explicit(x,symbols[0], select=second["algorithm_id"], execute=False)
    if first["algorithm_id"] >= 0 and second["algorithm_id"] >= 0 and negative["status"] != -2:
        raise DiagnosticError("wrong algorithm identity was not rejected")

    # Preserve both true 1417-token chunks, with one pad before/after each.
    # The original target owner row is either the first or second row.
    if i not in (0,1) or j not in (0,1417):
        raise DiagnosticError("observed owner placement does not admit padded 1418 replay")
    padded_first = torch.nn.functional.pad(y[:1417], (0,0,i,1-i))
    padded_second = torch.nn.functional.pad(y[1417:], (0,0,i,1-i))
    y_pad = padded_first if j == 0 else padded_second
    pad_matrix = stock(y_pad,w)
    z_pad = pad_matrix[i]
    equal_owner_inputs = (x[i:i+1417] == y[j:j+1417]).all(dim=1)
    cpu_equal = equal_owner_inputs.cpu()
    def mismatching_owner_rows(result):
        if result is None:
            return None
        differences = (result.detach().cpu() != full_target[i:i+1417].detach().cpu()).any(dim=1)
        return int((differences & cpu_equal).sum())

    # Native peer groups are genuine captures; swapping their order preserves each group.
    swapped = torch.cat((y[1417:], y[:1417]))
    swap_j = (j + 1417) % len(y)
    swapped_pin, permutation = (explicit(swapped,symbols[0],select=first["algorithm_id"])
                                if first["status"] == 0 else (None, {"status":"target_not_admitted"}))
    fp64 = fp64_bf16_reference(x[i],w)
    def diff(u,v):
        return int(torch.count_nonzero(u.detach().cpu()!=v.detach().cpu()))
    info = {
        "stock_sha256":[fingerprint(baseline_a),fingerprint(baseline_b)],
        "owner_rows":[i,j],"dtype":"bf16","compute":"FP32","row_major_leading_dims":[2048,2048,4608],
        "direct_target":first,"direct_verifier_stock":second,"same_target_algorithm":candidate,
        "wrong_algorithm_negative":negative,
        "peer_group_swap":permutation,
        "matching_owner_input_rows":int(cpu_equal.sum()),
        "target_explicit_batch_matches_stock":chosen is not None and diff(chosen,full_target)==0,
        "pin_owner_rows_differ":mismatching_owner_rows(None if pin is None else pin[j:j+1417]),
        "swap_pin_owner_rows_differ":mismatching_owner_rows(
            None if swapped_pin is None else swapped_pin[swap_j:swap_j+1417]),
        "padding_owner_rows_differ":mismatching_owner_rows(pad_matrix[i:i+1417]),
        "target_stock_exact":chosen is not None and diff(chosen[i],baseline_a)==0,
        "verifier_stock_exact":other is not None and diff(other[j],baseline_b)==0,
        "pin_preserves_target":pin is not None and diff(pin[j],baseline_a)==0,
        "fp64_differences_stock":[diff(baseline_a,fp64),diff(baseline_b,fp64)],
        "padding":{
            "owner_vs_stock_target_differences":diff(z_pad,baseline_a),
            "owner_vs_fp64_differences":diff(z_pad,fp64),
            "two_batch_warm_gpu_ms":warm_gpu_median_ms(lambda:(stock(padded_first,w),stock(padded_second,w))),
        },
    }
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("library","target","verifier","dispatch_receipt"):
        p.add_argument(name,type=Path)
    p.add_argument("--algorithm", type=int, default=-1,
                   help="Explicitly selected runtime-local algorithm ID; default requires a unique symbol lookup")
    args=p.parse_args()
    print(json.dumps(replay(args.library,args.target,args.verifier,args.dispatch_receipt,args.algorithm),indent=2))


if __name__=="__main__":
    main()
