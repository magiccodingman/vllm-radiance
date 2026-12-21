#!/usr/bin/env python3
"""Verify upstream draft-cache ownership and retain the CPU-hit convoy correction.

The legacy EAGLE group marker was superseded by per-layer manager selection.
Only draft layers that project context KV can use the DFlash sliding tail.

It also applies the bounded scheduling correction proposed in upstream
#44295: a request sharing keys with an in-flight CPU load recomputes instead of
waiting behind a serialized load convoy. Duplicate CPU loads remain blocked.

Idempotent; exact-anchor guarded; ast.parse checked before writing.
"""

import sysconfig
from pathlib import Path

from _patchlib import apply


LIB = Path(sysconfig.get_paths()["purelib"])


def patch_cache_group_annotation() -> None:
    """v0.35 assigns draft-only window policy during layer construction."""
    contracts = {
        "vllm/v1/worker/gpu/attn_utils.py": (
            "if attn_module.is_draft_layer:", "layer_config = replace(layer_config, is_draft=True)",
        ),
        "vllm/model_executor/layers/attention/attention.py": (
            "self.is_draft_layer\n                and spec_config is not None\n"
            "                and spec_config.speculator_config.projects_context_kv",
            "return DFlashSlidingWindowManager.layer_config(",
        ),
        "vllm/v1/core/single_type_kv_cache_manager.py": (
            "class DFlashSlidingWindowManager(SlidingWindowManager):",
            "self.num_speculative_tokens * self.max_in_flight_steps",
            "first_block = max(num_request_tokens - num_retained_tokens, 0) // block_size",
        ),
    }
    for relative, required in contracts.items():
        source = (LIB / relative).read_text()
        for fragment in required:
            if fragment not in source:
                raise SystemExit(f"Upstream draft-cache identity contract drift: {relative}: {fragment}")
    print("OK upstream draft-cache identities and DFlash prefix safety")


def patch_shared_prefix_convoy() -> None:
    path = (
        LIB
        / "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
    )
    apply(
        path,
        '''                if any(key in self._chunks_being_loaded for key in offload_keys):
                    # Hit chunks are being loaded, so delay the request.
                    logger.debug(
                        "Delaying request %s since some of its"
                        " chunks are already being loaded",
                        req_status.req.request_id,
                    )
                    return None, full_attention_hit_boundary
''',
        '''                if any(key in self._chunks_being_loaded for key in offload_keys):
                    # Preserve the no-duplicate-load guard without serializing
                    # every request sharing this prefix behind one transfer.
                    # This request recomputes while the first load warms APC.
                    logger.debug(
                        "Skipping CPU hit for request %s since some of its"
                        " chunks are already being loaded",
                        req_status.req.request_id,
                    )
                    return -1, None
''',
        "Skipping CPU hit for request %s since some of its",
        "kv-offload restore: avoid shared-prefix load convoy",
    )

    anchor = "        num_hit_tokens = self._lookup_partial_tail_hit(\n"
    apply(
        path, anchor,
        '''        if complete_hit == -1:
            # A complete-chunk load is in flight. Skip both lookup paths.
            req_status.partial_tail_boundary = None
            return 0
''' + anchor,
        "if complete_hit == -1:",
        "kv-offload restore: skip partial lookup during duplicate load",
    )


patch_cache_group_annotation()
patch_shared_prefix_convoy()
