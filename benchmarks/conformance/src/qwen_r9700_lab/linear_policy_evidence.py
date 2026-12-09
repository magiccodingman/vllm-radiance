"""Independent arithmetic evidence for matching native linear operands."""

from .diagnostic_contract import DiagnosticError


def round_fp64_to_bf16(value):
    """Round finite FP64 tensors directly to BF16, including ties and subnormals."""
    import torch

    if value.dtype != torch.float64 or not bool(torch.isfinite(value).all()):
        raise DiagnosticError("direct BF16 rounding requires finite FP64 values")
    magnitude = value.abs()
    mantissa, exponent = torch.frexp(magnitude)
    normal = (exponent + 125) * 128 + torch.round(mantissa * 256).to(torch.int32)
    subnormal = torch.round(magnitude.clamp(max=2.0**-126) * 2.0**133).to(torch.int32)
    payload = torch.where(exponent >= -125, normal, subnormal).clamp_(0, 0x7F80)
    # frexp(0) returns exponent zero, which would otherwise encode a normal value.
    payload = torch.where(magnitude != 0, payload, 0)
    sign = torch.signbit(value).to(torch.int32) << 15
    return (payload | sign).to(torch.int16).view(torch.bfloat16)


def fp64_bf16_reference(row, weight, *, direct=False):
    """Accumulate one BF16 row in FP64 with explicit historical or direct rounding."""
    import torch

    if (row.ndim != 1 or weight.ndim != 2 or row.shape[0] != weight.shape[1]
            or row.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16):
        raise DiagnosticError("invalid BF16 row and weight shard")
    cpu_row = row.detach().cpu().double()
    output = torch.cat([tile.detach().cpu().double() @ cpu_row for tile in weight.split(256)])
    return round_fp64_to_bf16(output) if direct else output.to(torch.bfloat16)


def compare_linear_policies(*, reference, stock_target, policies):
    """Count exact BF16 differences separately for geometry, target and oracle."""
    import torch

    def differences(left, right):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise DiagnosticError("linear policy compared different output ABIs")
        return int(torch.count_nonzero(
            left.detach().cpu().contiguous().view(torch.int16)
            != right.detach().cpu().contiguous().view(torch.int16)
        ))

    return {
        name: {
            "geometry_differences": differences(target, alternate),
            "stock_target_differences": differences(target, stock_target),
            "target_vs_fp64_differences": differences(target, reference),
            "alternate_vs_fp64_differences": differences(alternate, reference),
        }
        for name, (target, alternate) in policies.items()
    }


def strided_library_rows(rows, weight):
    """Replay the bias-free Flash-Next R7 zero-stride weight method."""
    import torch

    if rows.shape[0] == 1:
        return torch.nn.functional.linear(rows, weight)
    shared = weight.t().unsqueeze(0).expand(rows.shape[0], -1, -1)
    return torch.bmm(rows.unsqueeze(1), shared).squeeze(1)


def warm_gpu_median_ms(operation, repetitions=5):
    """Measure one prefaulted operation with bounded in-stream GPU timing."""
    from statistics import median

    import torch

    operation()
    times = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return median(times)


def validate_bf16_certificate_range(value):
    """Require the exponent envelope used by the absolute-product error bound."""
    import torch

    if value.dtype != torch.bfloat16 or value.device.type != "cpu":
        raise DiagnosticError("certificate envelope requires BF16 host operands")
    nonzero = value[value != 0].abs()
    if (not len(nonzero) or not bool(torch.isfinite(nonzero).all())
            or nonzero.min() < 2.0**-55 or nonzero.max() > 2.0**40):
        raise DiagnosticError("BF16 data exceeds the screened FP32 exponent envelope")


def partitioned_projection(
    weight,
    *,
    width=16,
    temporary_limit=32 * 1024**2,
    weight_limit=None,
    gather_rows=32,
    recompute=None,
    direct=False,
    interval_round=None,
    masked_recompute=None,
    sum_partials=None,
    bf16_products=False,
    partial_product=None,
    fused_center=None,
    magnitude_bound=None,
    partition_interval=None,
):
    """Build bounded diagnostic partitioned and selectively corrected BF16 projections."""
    import torch

    wide_partials = width in (32, 64, 128) and bf16_products and partial_product is not None
    if (weight.ndim != 2 or weight.dtype != torch.bfloat16
            or type(width) is not int or not (0 < width <= 16 or wide_partials) or weight.shape[1] % width or gather_rows < 1
            or (fused_center is not None and (not bf16_products or width != 16))
            or (partition_interval is not None and (fused_center is not None or interval_round is None))
            or (interval_round is not None and not direct)
            or (masked_recompute is not None and (interval_round is None or recompute is not None))
            or torch.get_float32_matmul_precision() != "highest"):
        raise DiagnosticError("invalid partitioned BF16 projection descriptor")
    channels, inner = weight.shape
    blocks = inner // width
    largest_weight_buffer = channels * inner * 8
    if weight_limit is None:
        weight_limit = temporary_limit
    if largest_weight_buffer > weight_limit:
        raise DiagnosticError("partitioned projection weights exceed memory bound")
    product_weight = weight if bf16_products else weight.float()
    grouped_weights = product_weight.reshape(channels, blocks, width).permute(1, 2, 0).contiguous()
    weight_norm = weight.double().norm(dim=1)
    eps32, eps64 = 2.0**-24, 2.0**-53
    budget = width * eps32 / (1 - width * eps32) + 4 * inner * eps64 / (1 - inner * eps64)

    def estimate(rows, mark=None, *, interval_error=None):
        if (rows.ndim != 2 or rows.shape[1] != inner or rows.dtype != torch.bfloat16
                or rows.device != weight.device or not 0 < len(rows)
                or blocks * len(rows) * channels * 4 > temporary_limit):
            raise DiagnosticError("partitioned projection partials exceed descriptor or memory bound")
        product_rows = rows if bf16_products else rows.float()
        grouped_inputs = product_rows.reshape(len(rows), blocks, width).transpose(0, 1)
        if mark is not None:
            mark("input_pack")
        if fused_center is not None:
            center = fused_center(grouped_inputs, grouped_weights)
            if mark is not None:
                mark("batched_product")
                mark("fp64_sum")
            return center
        if partial_product is not None:
            partial = partial_product(grouped_inputs, grouped_weights)
        elif bf16_products:
            partial = torch.bmm(grouped_inputs, grouped_weights, out_dtype=torch.float32)
        else:
            partial = torch.bmm(grouped_inputs, grouped_weights)
        if mark is not None:
            mark("batched_product")
        if interval_error is not None:
            result = partition_interval(partial, interval_error)
            if mark is not None:
                mark("sum_interval")
            return result
        center = partial.sum(dim=0, dtype=torch.float64) if sum_partials is None else sum_partials(partial)
        if mark is not None:
            mark("fp64_sum")
        return center

    def round_values(values):
        return round_fp64_to_bf16(values) if direct else values.to(torch.bfloat16)

    def selective(rows, mark=None):
        center = estimate(rows, mark) if partition_interval is None else None
        if magnitude_bound is None:
            error = rows.double().norm(dim=1)[:, None] * weight_norm[None, :] * budget
        else:
            estimate_bound = magnitude_bound(rows) * budget
            error = torch.nextafter(estimate_bound, torch.full_like(estimate_bound, torch.inf))
        if mark is not None:
            mark("error_bound")
        if partition_interval is not None:
            result, differing = estimate(rows, mark, interval_error=error)
        elif interval_round is None:
            low = torch.nextafter(center - error, torch.full_like(center, -torch.inf))
            high = torch.nextafter(center + error, torch.full_like(center, torch.inf))
            differing = round_values(low).view(torch.int16) != round_values(high).view(torch.int16)
            result = round_values(center)
        else:
            result, differing = interval_round(center, error)
        if mark is not None and partition_interval is None:
            mark("interval")
        if masked_recompute is not None:
            output = masked_recompute(rows, weight, differing, result)
            if mark is not None:
                mark("masked_fallback")
            return output, None
        uncertain = differing.nonzero()
        if recompute is not None:
            return recompute(rows, weight, uncertain.contiguous(), result), len(uncertain)
        rows_per_gather = min(gather_rows, temporary_limit // (inner * 8))
        if rows_per_gather < 1:
            raise DiagnosticError("partitioned projection fallback exceeds memory bound")
        for pairs in uncertain.split(rows_per_gather):
            row_ids, columns = pairs.T
            products = rows[row_ids].double() * weight[columns].double()
            result[row_ids, columns] = round_values(products.sum(dim=1))
        return result, len(uncertain)

    return estimate, selective


def exact_dot_rounds_to_bf16(row, weight, value):
    """Adjudicate a disputed finite BF16 output with exact rational products."""
    from fractions import Fraction

    import torch

    if (row.shape != weight.shape or row.ndim != 1 or value.numel() != 1
            or any(tensor.dtype != torch.bfloat16 for tensor in (row, weight, value))):
        raise DiagnosticError("invalid exact BF16 dot operands")
    candidate = value.detach().cpu().reshape(())
    low = torch.nextafter(candidate, torch.full_like(candidate, -torch.inf))
    high = torch.nextafter(candidate, torch.full_like(candidate, torch.inf))
    if not bool(torch.isfinite(torch.stack((low, candidate, high))).all()):
        raise DiagnosticError("exact BF16 dot midpoint requires finite neighbors")
    exact = sum(Fraction(a) * Fraction(b) for a, b in
                zip(row.detach().cpu().tolist(), weight.detach().cpu().tolist(), strict=True))
    lower = (Fraction(low.item()) + Fraction(candidate.item())) / 2
    upper = (Fraction(high.item()) + Fraction(candidate.item())) / 2
    even = not (candidate.view(torch.int16).item() & 1)
    return lower < exact < upper or (even and exact in (lower, upper))


def certify_fp64_bf16_projection(rows, weight):
    """Certify direct rounding or resolve uncertain words by exact rational arithmetic."""
    import torch

    if (rows.ndim != 2 or weight.ndim != 2 or not len(rows) or not len(weight)
            or rows.shape[1] != weight.shape[1]
            or max(rows.numel(), weight.numel(), len(rows) * len(weight)) * 8 > 32 * 1024**2):
        raise DiagnosticError("BF16 projection exceeds reference certification bounds")
    validate_bf16_certificate_range(rows)
    validate_bf16_certificate_range(weight)
    weight64 = weight.double()
    width = weight.shape[1]
    eps = 2.0**-53
    # Covers dot-product error and the two computed Euclidean norms. The
    # screened exponents exclude FP64 underflow and overflow in these sums.
    gamma = 8 * width * eps / (1 - 8 * width * eps)
    out, checked, failures = [], [], []
    weight_norm = weight64.norm(dim=1)
    for offset in range(0, len(rows), 64):
        chunk = rows[offset:offset + 64]
        data = chunk.double()
        center = data @ weight64.T
        reference = round_fp64_to_bf16(center)
        radius = data.norm(dim=1)[:, None] * weight_norm[None, :] * gamma
        lower = torch.nextafter(center - radius, torch.full_like(center, -torch.inf))
        upper = torch.nextafter(center + radius, torch.full_like(center, torch.inf))
        uncertain = (round_fp64_to_bf16(lower).view(torch.int16)
                     != round_fp64_to_bf16(upper).view(torch.int16)).nonzero().tolist()
        if len(checked) + len(uncertain) > 256:
            raise ValueError("QSA exact adjudication exceeded the bounded rational workload")
        for row, column in uncertain:
            checked.append([offset + row, column])
            if not exact_dot_rounds_to_bf16(chunk[row], weight[column], reference[row, column]):
                failures.append([offset + row, column])
        out.append(reference)
    combined = torch.cat(out)
    return combined, dict(words=combined.numel(), fp64_interval_certified=combined.numel() - len(checked),
                          exact_rational_checks=len(checked), rational_coordinates=checked,
                          failed_coordinates=failures)


def certify_tiled_fp64_bf16_projection(rows, weight, *, output_tile=512):
    """Certify the projection with bounded FP64 output-channel tiles."""
    import torch

    if type(output_tile) is not int or output_tile < 1:
        raise DiagnosticError("invalid output tile for projection certification")
    pieces, accounts = [], []
    for tile in weight.split(output_tile, dim=0):
        value, account = certify_fp64_bf16_projection(rows, tile)
        if account["failed_coordinates"]:
            raise ValueError("full-width BF16 independent reference failed direct rounding")
        pieces.append(value)
        accounts.append(account)
    return torch.cat(pieces, dim=1), accounts


def compare_logit_rows(x, y, token):
    """Compare same-history scores on identical token support without recasting raw evidence."""
    import numpy as np

    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    if (x.ndim != 1 or x.shape != y.shape or type(token) is not int or not 0 <= token < len(x)
            or np.any(np.isnan(x) | np.isposinf(x) | np.isnan(y) | np.isposinf(y))):
        raise ValueError("invalid logits for distribution comparison")
    valid = np.isfinite(x)
    if not valid[token] or valid.sum() < 2 or not np.array_equal(valid, np.isfinite(y)):
        raise ValueError("incompatible finite token support")
    a, b = x[valid], y[valid]
    normalizer_a = np.logaddexp.reduce(a)
    normalizer_b = np.logaddexp.reduce(b)
    pa, pb = a - normalizer_a, b - normalizer_b
    delta = b - a

    def margin(values):
        return float(np.max(values) - np.partition(values, -2)[-2])

    return dict(
        vocabulary_size=len(x), finite_tokens=int(valid.sum()),
        changed_values=int(np.count_nonzero(delta)),
        max_abs_logit_delta=float(np.abs(delta).max()),
        rms_logit_delta=float(np.sqrt(np.mean(delta ** 2))),
        kl_from_first=float(np.sum(np.exp(pa) * (pa - pb))),
        chosen_logprob_delta=float((y[token] - normalizer_b) - (x[token] - normalizer_a)),
        same_top_token=bool(np.argmax(x) == np.argmax(y)),
        top_margin_first=margin(a), top_margin_second=margin(b),
    )
