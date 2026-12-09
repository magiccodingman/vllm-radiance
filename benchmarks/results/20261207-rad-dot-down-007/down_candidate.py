"""Scoped low-rank fixed-accumulation candidate and bounded operation timing."""
from pathlib import Path

ARM = Path("/width-layer-captures/down-candidate-enabled")


def candidate(x, weight, low):
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight[:low])


def layer3_override(module, x, stock):
    if not ARM.is_file():
        return stock
    return candidate(x, module.input_mix_weight_down_block_inject.weight, module.hc_lowrank)


def compare_candidate(x, row, normalized, weight, low, linear, compare):
    import torch

    def sample(call):
        # The result is discarded. Dedicated profiler evidence is separate.
        records = []
        for _ in range(3):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            call()
            b.record()
            b.synchronize()
            records.append(a.elapsed_time(b))
        return records

    fixed = candidate(x, weight, low)
    one = candidate(normalized, weight, low)
    return {
        "fixed": compare(fixed[row].cpu()),
        "one": compare(one[0].cpu()),
        "matches_fixed_one": torch.equal(fixed[row], one[0]),
        "stock_ms": sample(lambda: linear(x)),
        "candidate_ms": sample(lambda: candidate(x, weight, low)),
    }
