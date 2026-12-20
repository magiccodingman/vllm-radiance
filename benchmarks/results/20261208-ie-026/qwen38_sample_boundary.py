"""Capture the real sampler boundary for one marked, synthetic TP2 request."""

import os
from pathlib import Path


def sample(runner, scheduler_output, logits, metadata):
    """Preserve the native sampler return and retain at most four logits rows."""
    import torch
    from ie026_native_trace import REQUEST, digest

    scheduled = scheduler_output.num_scheduled_tokens
    matching = [request_id for request_id in scheduled if REQUEST.fullmatch(request_id)]
    if not matching:
        return runner._sample(logits, metadata)
    if (len(scheduled) != 1 or logits is None or logits.ndim != 2
            or not 1 <= logits.shape[0] <= 4
            or runner.sampler.logprobs_mode != "raw_logprobs"):
        raise ValueError("unexpected marked sampler descriptor")
    if logits.numel() * logits.element_size() > 4 * 1024 * 1024:
        raise ValueError("sampler capture exceeds four MiB")
    raw = logits.detach().cpu().contiguous()
    target, bonus = [], []
    if metadata is not None:
        target = metadata.target_logits_indices.tolist()
        bonus = metadata.bonus_logits_indices.tolist()
        if len(bonus) != 1 or sorted(target + bonus) != list(range(len(raw))):
            raise ValueError("verifier logit indices do not partition the native rows")
    result = runner._sample(logits, metadata)
    scores = result.logprobs_tensors
    if scores is None or scores.logprobs.shape != scores.logprob_token_ids.shape:
        raise ValueError("marked sampler returned no aligned scores")
    step = getattr(runner, "_ie026_trace_step", 0) - 1
    if not 0 <= step < 8:
        raise ValueError("unexpected raw logit observation step")
    rank = torch.distributed.get_rank()
    path = Path(f"/ie026-capture/sample-step{step}-rank{rank}.pt")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        torch.save({
            "rank": rank, "step": step, "raw": raw,
            "raw_digests": [digest(row) for row in raw],
            "target": target, "bonus": bonus,
            "sampled": result.sampled_token_ids.detach().cpu(),
            "score_ids": scores.logprob_token_ids.detach().cpu(),
            "scores": scores.logprobs.detach().cpu(),
        }, out)
    return result


def stage(source):
    old = "            sampler_output = self._sample(logits, spec_decode_metadata)"
    if source.count(old) != 1:
        raise ValueError("sampler observation anchor drift")
    new = (
        "            from qwen38_sample_boundary import sample as observe_ie026_sample\n"
        "            sampler_output = observe_ie026_sample(\n"
        "                self, scheduler_output, logits, spec_decode_metadata\n"
        "            )"
    )
    result = source.replace(old, new, 1)
    compile(result, "<Qwen3.8 sampler observer>", "exec")
    return result
