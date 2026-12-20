"""Stage the pinned ROCm paged continuation candidate for isolated eager runs."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

SOURCE = "1b6ee62a95c94542c345cdc676bec6e8a653bf703f2fbce96af7bf2319d08ce7"
ANCHOR = "        # Compute attention and update output up to `num_actual_tokens`.\n"
CANDIDATE = '''
        # Experimental eager single-sequence continuation. KV was written by
        # do_kv_cache_update before entering this attention backend.
        if (
            __import__("os").environ.get("RADIANCE_TEST_Q38_PAGED_CONTINUATION") == "1"
            and 2 <= num_actual_tokens <= 4
            and max_seqlen_q == num_actual_tokens
            and num_actual_tokens < max_seqlen_k <= 2048
            and block_table.shape[0] == 1
            and cu_seqlens_q.shape == (2,)
            and seqused_k.shape == (1,)
            and attn_metadata.causal
            and self.kv_cache_dtype.startswith("fp8")
            and key_cache.element_size() == value_cache.element_size() == 1
            and key_cache.shape[-2] == value_cache.shape[-1] == 2048
            and query.dtype == output.dtype == torch.bfloat16
            and output_scale is None
            and self.alibi_slopes is None
            and self.sinks is None
            and self.sliding_window[0] <= 0
            and not torch.cuda.is_current_stream_capturing()
            and cu_seqlens_q.tolist() == [0, num_actual_tokens]
            and seqused_k.tolist() == [max_seqlen_k]
            and 0 <= int(block_table[0, 0]) < min(len(key_cache), len(value_cache))
        ):
            chunked_prefill_paged_decode(
                query=query[:num_actual_tokens],
                key=None,
                value=None,
                output=output[:num_actual_tokens],
                kv_cache_dtype=self.kv_cache_dtype,
                key_cache=key_cache.view(torch.uint8),
                value_cache=value_cache.view(torch.uint8),
                block_table=block_table.repeat(num_actual_tokens, 1),
                query_start_loc=cu_seqlens_q.new_tensor(list(range(num_actual_tokens + 1))),
                seq_lens=seqused_k.new_tensor(
                    list(range(max_seqlen_k - num_actual_tokens + 1, max_seqlen_k + 1))
                ),
                max_seq_len=max_seqlen_k,
                max_query_len=1,
                k_scale=layer._k_scale,
                v_scale=layer._v_scale,
                sliding_window=self.sliding_window[0],
                sm_scale=self.scale,
                causal=True,
            )
            logger.info_once("Radiance experimental paged continuation dispatched")
            return output

'''


def stage(raw):
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("pinned ROCm attention source drift")
    result = replace(raw.decode(), ANCHOR, CANDIDATE + ANCHOR)
    compile(result, "<ROCm paged continuation candidate>", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(stage(args.source.read_bytes()), end="")
