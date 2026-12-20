"""Extend the authenticated layer-three attention probe to the later packet rows."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace

SOURCE = {
    "control": "233345f9e51b0789bc630a870c318644a057c53f2d6700e09a2332e29a9d924f",
    "mtp": "07e812f8942986fd0d7777a568eff89bb7223732e55301866aaf57932abe949a",
}

HOOK = '''
            later_packet = [pos for _, pos in targets]
            if later_packet in ([13], [14], [12, 13, 14, 15]):
                later_rows = tuple(pos for pos in later_packet if pos in (13, 14))
                later_attention = modules[3].self_attn
                if type(later_attention).__name__ != "Qwen3NextAttention":
                    raise ValueError("later attention descriptor changed")
                later_stages = {pos: {} for pos in later_rows}

                def later_capture(site):
                    def record(module, args, output):
                        if site == "core":
                            from vllm.model_executor.layers.attention.attention import get_attention_context
                            from vllm.v1.attention.ops.paged_attn import PagedAttention

                            metadata, descriptor, cache, _ = get_attention_context(module.layer_name)
                            count = len(later_packet)
                            impl = module.impl
                            if (descriptor is not module or type(impl).__name__ != "RocmAttentionImpl"
                                    or metadata.query_start_loc.tolist() != [0, count]
                                    or metadata.seq_lens.tolist() != [later_packet[-1] + 1]
                                    or metadata.max_query_len != count or not metadata.causal
                                    or metadata.block_table.shape[0] != 1 or len(args) != 3
                                    or args[0].dtype != torch.bfloat16 or output.dtype != torch.bfloat16
                                    or args[0].shape[0] != count or output.shape[0] != count
                                    or not impl.kv_cache_dtype.startswith("fp8")
                                    or impl.alibi_slopes is not None or impl.sinks is not None
                                    or impl.sliding_window[0] > 0):
                                raise ValueError("later attention cache or request geometry changed")
                            keys, values = PagedAttention.split_kv_cache(cache, impl.num_kv_heads, impl.head_size)
                            page = int(metadata.block_table[0, 0])
                            if (keys.element_size() != 1 or values.element_size() != 1
                                    or keys.shape[-2] != 2048 or values.shape[-1] != 2048
                                    or not 0 <= page < min(len(keys), len(values))):
                                raise ValueError("later FP8 cache layout changed")
                        for pos in later_rows:
                            row = later_packet.index(pos)
                            stages = later_stages[pos]
                            if site in stages:
                                raise ValueError("duplicate later attention tap")
                            stages[site] = {"inputs": fingerprints(args, [row]),
                                            "output": fingerprints(output, [row])}
                            if site == "core":
                                end = pos + 1
                                stages[site]["logical_cache"] = {
                                    "dtype": impl.kv_cache_dtype,
                                    "scales": [module._k_scale.item(), module._v_scale.item()],
                                    "keys": digest(keys.view(torch.uint8)[page, :, :, :end, :].contiguous()),
                                    "values": digest(values.view(torch.uint8)[page, :, :, :end].contiguous()),
                                }
                            if site == "output":
                                if list(stages) != ["qkv", "core", "output"]:
                                    raise ValueError("incomplete later attention taps")
                                rank = torch.distributed.get_rank()
                                path = Path(f"/ie026-capture/later-attention-p{pos}-rank{rank}.json")
                                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
                                    json.dump({"rank": rank, "position": pos, "packet": later_packet,
                                               "stages": stages}, out)
                    return record

                for site, module in (("qkv", later_attention.qkv_proj), ("core", later_attention.attn),
                                     ("output", later_attention.o_proj)):
                    stack.callback(module.register_forward_hook(later_capture(site)).remove)

'''


def stage(raw, role):
    if sha256(raw).hexdigest() != SOURCE[role]:
        raise ValueError("consecutive GDN observer source drift")
    source = raw.decode()
    anchor = "        with ExitStack() as stack:\n"
    source = replace(source, anchor, anchor + HOOK)
    if role == "mtp":
        anchor = '                                stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])'
        source = replace(source, anchor, anchor + '''
                                for pos in later_rows:
                                    later_stages[pos]["core"]["paged_shadow"] = fingerprints(
                                        result.reshape_as(output), [packet.index(pos)])
''')
    compile(source, "<Qwen3.8 later layer-three attention observer>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=SOURCE)
    args = parser.parse_args()
    print(stage(args.source.read_bytes(), args.role), end="")
