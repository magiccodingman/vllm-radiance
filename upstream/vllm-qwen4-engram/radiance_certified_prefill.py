"""Opt-in certified prefill on pinned Qwen4 projection descriptors."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from functools import lru_cache
import json
import os
from pathlib import Path
import re

import torch

from vllm.radiance_qsa_backend import live_graph_boundary

REQUEST=re.compile(r"cmpl-ie026-mhm-(stock|cert|check)-[0-9]+-0(?:-[0-9a-f]{8})?")
CACHE_DIAGNOSTIC = re.compile(r"cmpl-ie026-mhm-cert-(1402|1403)-0(?:-[0-9a-f]{8})?")
SCOPE = ContextVar("radiance_certified_prefill", default=None)
WEIGHTS={}
MAX_ROWS=512
WIDTHS={"main_qkv":4608,"gdn_qkvz":6144}


@lru_cache(maxsize=1)
def manifest():
    location = os.environ.get("RADIANCE_CERTIFIED_PREFILL_MANIFEST")
    expected = os.environ.get("RADIANCE_CERTIFIED_PREFILL_SHA256")
    if location is None and expected is None:
        return None
    if not location or not expected or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("certified prefill requires a manifest and its SHA-256")
    with Path(location).open("rb") as file:
        payload = file.read(8193)
    if len(payload) > 8192 or sha256(payload).hexdigest() != expected:
        raise ValueError("certified prefill manifest exceeds its bound or digest changed")
    data = json.loads(payload)
    ranks = {"0"} if os.getenv("RADIANCE_CERTIFIED_PREFILL_TP1_TILED") == "1" else {"0", "1"}
    if (not isinstance(data, dict) or set(data) != ranks
            or any(not isinstance(sites, dict) or set(sites) != set(WIDTHS)
                   or any(not isinstance(x, str) or not re.fullmatch(r"[0-9a-f]{64}", x)
                          for x in sites.values()) for sites in data.values())):
        raise ValueError("certified prefill requires both pinned projection weights per TP rank")
    return data


def grouped_prefill_rows(batch, graph_mode, marked, positions):
    """Resolve one marked fresh prefill in a bounded two-request batch."""
    rows = batch.num_tokens
    starts = batch.query_start_loc.tolist()
    if (graph_mode != "NONE" or len(marked) != 2 or len(set(batch.req_ids)) != 2
            or rows != batch.num_tokens_after_padding or rows != len(positions)
            or len(starts) != 3 or starts[0] != 0 or starts[-1] != rows
            or any(not 0 < right - left <= MAX_ROWS
                   for left, right in zip(starts, starts[1:]))):
        raise ValueError("unsupported grouped certified prefill geometry")
    lengths = [right - left for left, right in zip(starts, starts[1:])]
    if (batch.num_computed_prefill_tokens_np.tolist() != [0, 0]
            or batch.prefill_len_np.tolist() != lengths
            or batch.is_prefilling_np.tolist() != [True, True]):
        raise ValueError("grouped certified prefill requires two complete uncomputed prefills")
    if any(positions[left:right] != list(range(right - left))
           for left, right in zip(starts, starts[1:])):
        raise ValueError("grouped certified prefill requires two fresh contiguous prompts")
    slot = next(i for i, marker in enumerate(marked) if marker is not None)
    return slice(starts[slot], starts[slot + 1])


def cache_producer_prefill(batch, graph_mode):
    """Admit one complete eager prompt spanning the measured hybrid block."""
    rows = batch.num_tokens
    return (
        os.getenv("RADIANCE_CERTIFIED_PREFILL_CACHE_PRODUCER") == "1"
        and os.getenv("RADIANCE_CERTIFIED_PREFILL_ROW_TILES") == "1"
        and graph_mode == "NONE"
        and rows == 2177
        and batch.query_start_loc.tolist() == [0, rows]
        and batch.num_computed_prefill_tokens_np.tolist() == [0]
        and batch.prefill_len_np.tolist() == [rows]
        and batch.is_prefilling_np.tolist() == [True]
    )


def stock_spec_verify(batch, graph_mode, positions):
    """Recognize an eager native verifier packet with one request owner."""
    drafts = getattr(batch, "num_draft_tokens", 0)
    per_request = getattr(batch, "num_draft_tokens_per_req", None)
    rows = batch.num_tokens
    return (
        graph_mode == "NONE"
        and len(batch.req_ids) == 1
        and 1 <= drafts <= 3
        and per_request is not None and per_request.tolist() == [drafts]
        and rows == drafts + 1 == batch.num_tokens_after_padding
        and batch.query_start_loc.tolist() == [0, rows]
        and batch.is_prefilling_np.tolist() == [False]
        and len(positions) == rows and positions[0] > 0
        and positions == list(range(positions[0], positions[0] + rows))
    )


@contextmanager
def scope(batch, graph_mode):
    if manifest() is None:
        yield
        return
    marked=[REQUEST.fullmatch(x) for x in batch.req_ids]
    marks=[m for m in marked if m is not None]
    if not marks:
        yield
        return
    num=batch.num_tokens
    positions=batch.positions.tolist()
    if (os.getenv("RADIANCE_CERTIFIED_PREFILL_ALLOW_STOCK_SPEC_VERIFY") == "1"
            and stock_spec_verify(batch, graph_mode, positions)):
        yield
        return
    allow_stock_full_decode = (
        len(marked) == 1 and graph_mode == "FULL"
        and os.getenv("RADIANCE_CERTIFIED_PREFILL_ALLOW_FULL_DECODE") == "1"
        and num == batch.num_tokens_after_padding == 1
        and bool(positions) and positions[0] > 0
    )
    if allow_stock_full_decode:
        yield
        return
    focal = slice(0, num)
    if (len(marked) == 2 and len(marks) == 1
            and os.getenv("RADIANCE_CERTIFIED_PREFILL_GROUPED") == "1"):
        focal = grouped_prefill_rows(batch, graph_mode, marked, positions)
    else:
        if len(marked)!=1 or graph_mode not in {"NONE","PIECEWISE"}:
            raise ValueError("certified held-out prefill requires exclusive eager or PIECEWISE execution")
        if len(positions)<num or num<1:
            raise ValueError("invalid held-out token metadata")
        if positions[0]>0:
            if num!=1:
                raise ValueError("unexpected grouped decode or second prefill in held-out experiment")
            yield
            return
        if ((num > MAX_ROWS and not cache_producer_prefill(batch, graph_mode))
                or num != batch.num_tokens_after_padding or positions[:num] != list(range(num))
                or (graph_mode == "PIECEWISE" and os.getenv("RADIANCE_QWEN4_LIVE_GRAPH_METADATA") != "1")):
            raise ValueError(
                f"held-out prefill geometry rejected: mode={graph_mode}, "
                f"rows={num}, padded={batch.num_tokens_after_padding}, "
                f"contiguous_positions={positions[:num]==list(range(num))}"
            )
    diagnostic = CACHE_DIAGNOSTIC.fullmatch(marks[0][0])
    if diagnostic and not cache_producer_prefill(batch, graph_mode):
        raise ValueError("cache projection isolation requires the eager cache producer fixture")
    isolated_site = {"1402": "main_qkv", "1403": "gdn_qkvz"}[diagnostic[1]] if diagnostic else None
    probe_site = os.getenv("RADIANCE_CERTIFIED_PREFILL_PROBE_SITE")
    if probe_site is not None:
        if (probe_site not in WIDTHS or diagnostic or len(marked) != 1
                or graph_mode != "NONE" or num > MAX_ROWS):
            raise ValueError("projection isolation requires one bounded eager prefill and a known site")
        isolated_site = probe_site
    token = SCOPE.set({"mode": marks[0][1], "rows": num, "focal": focal,
                       "request": marks[0][0], "sites": set(), "graph_mode": graph_mode,
                       "isolated_site": isolated_site})
    try:
        yield
        if SCOPE.get()["sites"]!=set(WIDTHS):
            raise ValueError("marked held-out prefill missed a required projection")
    finally:
        SCOPE.reset(token)


def exact_check(inputs, weight, candidate):
    from bf16_certified_digit_pipeline import same_bits
    from bf16_partials_device import fused_partition_center
    from qsa_exact_operation_panel import build_partitioned_exact_projection

    for start in range(0,len(weight),2048):
        stop=min(start+2048,len(weight))
        exact,_,_=build_partitioned_exact_projection(
            weight[start:stop].contiguous(),fused_center=fused_partition_center)
        for row_start in range(0, len(inputs), 128):
            row_stop = min(row_start + 128, len(inputs))
            if not same_bits(exact(inputs[row_start:row_stop]), candidate[row_start:row_stop, start:stop]):
                raise ValueError("authentic held-out output differs from the independent exact route")


def prepared_tile(inputs, weight):
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    rows, inner = inputs.shape
    width = weight.shape[0]
    descriptor = Descriptor(CertifiedArithmetic.STAGED, width, inner,
                            fallback_capacity=rows * width // 8)
    plan = PreparedProjection(descriptor, weight, rows)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = plan.run(inputs)
    end.record()
    if not torch.isfinite(result).all().item():
        raise ValueError("live certified output rejected before its consumer")
    return result, start.elapsed_time(end), plan.workspace_bytes + result.numel() * result.element_size()


def prepared_rows(inputs, weight, output):
    """Bound the staged workspace without changing any row's reduction."""
    if os.getenv("RADIANCE_CERTIFIED_PREFILL_ROW_TILES") != "1" or len(inputs) <= 128:
        return prepared_tile(inputs, weight)
    result = torch.empty_like(output)
    elapsed = peak = 0
    for start in range(0, len(inputs), 128):
        stop = min(start + 128, len(inputs))
        tile, tile_ms, tile_bytes = prepared_tile(inputs[start:stop], weight)
        result[start:stop].copy_(tile)
        elapsed += tile_ms
        peak = max(peak, tile_bytes)
        del tile
    return result, elapsed, peak + result.numel() * result.element_size()


@live_graph_boundary
def apply(site,inputs,stock,weight):
    state=SCOPE.get()
    if state is None:
        return
    rows=state["rows"]
    focal = state["focal"]
    tile_width = WIDTHS[site]
    rank = torch.distributed.get_rank()
    world = torch.distributed.get_world_size()
    expected = manifest()
    if world not in (1, 2) or len(expected) != world or str(rank) not in expected:
        raise ValueError("Live tensor-parallel layout does not match the certified manifest")
    width = tile_width * (2 if world == 1 else 1)
    if (site in state["sites"] or inputs.shape!=(rows,2048) or stock.shape!=(rows,width)
            or weight.shape!=(width,2048) or any(x.dtype!=torch.bfloat16 for x in (inputs,stock,weight))
            or not weight.is_contiguous() or not inputs.is_cuda):
        raise ValueError("unsupported live held-out descriptor")
    # Breakable graph replay can reconstruct a Tensor wrapper from a weak
    # reference. Bind cached authentication to the retained storage and view.
    layout = (weight.untyped_storage().data_ptr(), weight.storage_offset(),
              tuple(weight.shape), tuple(weight.stride()), weight.device, weight.dtype)
    old = WEIGHTS.get(site)
    if old is None:
        actual = sha256(weight.detach().cpu().view(torch.uint8).numpy()).hexdigest()
        if actual != expected[str(rank)][site]:
            raise ValueError("held-out loaded weight digest changed")
        version = None if weight.is_inference() else weight._version
        WEIGHTS[site] = (weight, version, layout)
    else:
        authenticated, version, expected_layout = old
        changed_version = version is not None and authenticated._version != version
        if layout != expected_layout or changed_version:
            raise ValueError("held-out graph weight storage, view, or version changed")
        if authenticated is not weight or version is None:
            actual = sha256(weight.detach().cpu().view(torch.uint8).numpy()).hexdigest()
            if actual != expected[str(rank)][site]:
                raise ValueError("held-out graph weight wrapper failed byte authentication")
    state["sites"].add(site)
    mode = state["mode"] if state.get("isolated_site") in (None, site) else "stock"
    report=dict(site=site,rank=rank,request=state["request"],mode=mode,rows=rows,graph_mode=state["graph_mode"],
                focal_start=focal.start,focal_rows=focal.stop-focal.start)
    if mode=="stock":
        result=stock
    else:
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("certified prefill callback must run outside native capture")
        contiguous = inputs[focal].contiguous()
        if world == 2:
            result, kernel_ms, temporary_bytes = prepared_rows(contiguous, weight, stock[focal])
        else:
            # Split output columns only. Each output retains the full K reduction.
            result = torch.empty_like(stock[focal])
            kernel_ms = temporary_bytes = 0
            for start in range(0, width, tile_width):
                stop = start + tile_width
                tile, elapsed, allocated = prepared_rows(
                    contiguous, weight[start:stop], stock[focal, start:stop],
                )
                result[:, start:stop].copy_(tile)
                kernel_ms += elapsed
                temporary_bytes = max(temporary_bytes, allocated)
                del tile
            temporary_bytes += result.numel() * result.element_size()
            report.update(tp_size=1, tile_widths=[tile_width, tile_width])
        if mode == "check":
            exact_check(contiguous, weight, result)
        report.update(certified_ms=kernel_ms, temporary_bytes=temporary_bytes,
                      exact_crosscheck=state["mode"] == "check")
    if receipt_dir := os.getenv("RADIANCE_CERTIFIED_PREFILL_RECEIPTS"):
        if os.getenv("RADIANCE_CERTIFIED_PREFILL_OPERAND_HASHES") == "1":
            if state["graph_mode"] != "NONE":
                raise ValueError("certified prefill operand hashes require eager execution")
            focal_inputs = inputs[focal].detach().contiguous()
            focal_result = stock[focal] if result is stock else result
            report.update(
                focal_input_sha256=sha256(focal_inputs.view(torch.uint8).cpu().numpy()).hexdigest(),
                focal_output_sha256=sha256(
                    focal_result.detach().contiguous().view(torch.uint8).cpu().numpy()
                ).hexdigest(),
            )
        with (Path(receipt_dir) / f"rank{rank}.jsonl").open("a") as log:
            print(json.dumps(report), file=log)
    if result is not stock:
        stock[focal].copy_(result)
