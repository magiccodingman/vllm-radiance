"""Stage bounded Qwen3.8 attention and logical-cache observations."""
import argparse
from pathlib import Path


def stage(source, *, cache=False, prefix_replay=False, substitute_paged=False,
          observe_family=False, family_toggle=False, family_cache=False,
          family_replay=False, family_substitute=False, batch_paged_shadow=False):
    if batch_paged_shadow and not family_replay:
        raise ValueError("Batched paged shadow requires the paired family replay")
    if family_substitute and not (family_replay and substitute_paged):
        raise ValueError("Layer-seven intervention requires both sealed attention replays")
    if family_replay and not (family_cache and prefix_replay):
        raise ValueError("Layer-seven shadow replay requires both cache and prefix replay")
    if family_cache and not (observe_family and (cache or prefix_replay)):
        raise ValueError("Layer-seven cache capture requires the established cache and family observers")
    anchor = "            yield\n    finally:\n        ACTIVE.reset(handle)\n"
    if source.count(anchor) != 1:
        raise ValueError("Qwen3.8 family observer moved or was already staged")
    replacement = """            if 14 in frame["positions"]:
                attention = modules[3].self_attn
                attention_indices = [indices[frame["positions"].index(14)]]
                if type(attention).__name__ != "Qwen3NextAttention":
                    raise ValueError("Qwen3.8 layer-three attention binding changed")
                sites = dict(qkv=attention.qkv_proj, core=attention.attn,
                             output=attention.o_proj)
                attention_rows = {}

                def observe_site(site):
                    def observe_projection(_module, args, output):
                        if site in attention_rows:
                            raise ValueError("Qwen3.8 attention site executed twice")
                        attention_rows[site] = {
                            "inputs": fingerprints(args, attention_indices),
                            "output": fingerprints(output, attention_indices),
                        }
                    return observe_projection

                for site, module in sites.items():
                    hook_handle = module.register_forward_hook(observe_site(site))
                    stack.callback(hook_handle.remove)
            yield
            if 14 in frame["positions"]:
                if attention_rows.keys() != sites.keys():
                    raise ValueError("Qwen3.8 attention observer missed a site")
                frame["states"]["layer3_attention"] = attention_rows
    finally:
        ACTIVE.reset(handle)
"""
    if cache or prefix_replay:
        marker = '                        attention_rows[site] = {'
        replacement = replacement.replace(marker, """                        if site == "core":
                            from vllm.model_executor.layers.attention.attention import get_attention_context
                            from vllm.v1.attention.ops.paged_attn import PagedAttention

                            metadata, layer, kv_cache, _ = get_attention_context(_module.layer_name)
                            if layer is not _module or type(layer.impl).__name__ != "RocmAttentionImpl":
                                raise ValueError("Qwen3.8 KV observer requires the pinned ROCm backend")
                            spans = metadata.query_start_loc.tolist()
                            lengths = metadata.seq_lens.tolist()
                            focal_row = attention_indices[0]
                            if (len(lengths) != 1 or len(spans) != 2
                                    or not 0 <= spans[0] <= focal_row < spans[1]
                                    or lengths[0] - (spans[1] - focal_row) != 14
                                    or not 15 <= lengths[0] <= 32 or not metadata.causal):
                                raise ValueError("Qwen3.8 KV observer logical geometry changed")
                            impl = layer.impl
                            keys, values = PagedAttention.split_kv_cache(
                                kv_cache, impl.num_kv_heads, impl.head_size)
                            block_size = values.shape[-1]
                            if not 0 < block_size == keys.shape[-2] or keys.element_size() != 1 or values.element_size() != 1:
                                raise ValueError("Qwen3.8 KV observer cache layout changed")
                            needed = 15
                            blocks = metadata.block_table[0, :(needed + block_size - 1) // block_size].tolist()
                            if len(blocks) != (needed + block_size - 1) // block_size or any(
                                    not 0 <= page < keys.shape[0] for page in blocks):
                                raise ValueError("Qwen3.8 KV observer invalid physical cache pages")
                            keys_u8, values_u8 = keys.view(torch.uint8), values.view(torch.uint8)
                            frame["states"]["layer3_logical_kv"] = {
                                "length": needed, "block_size": block_size,
                                "scales": [float(layer._k_scale.item()), float(layer._v_scale.item())],
                                "keys": [digest(keys_u8[blocks[i // block_size], :, :, i % block_size, :].contiguous())
                                         for i in range(needed)],
                                "values": [digest(values_u8[blocks[i // block_size], :, :, i % block_size].contiguous())
                                           for i in range(needed)],
                            }
""" + marker)
    if prefix_replay:
        marker = '                        attention_rows[site] = {'
        replacement = replacement.replace(marker, """                            if spans[1] - spans[0] == 4:
                                from vllm.v1.attention.ops.prefix_prefill import context_attention_fwd
                                from vllm.v1.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode

                                if (spans != [0, 4] or len(args) != 3 or metadata.max_query_len != 4
                                        or args[0].shape[0] != 4 or not impl.kv_cache_dtype.startswith("fp8")
                                        or impl.alibi_slopes is not None or impl.sinks is not None):
                                    raise ValueError("Qwen3.8 prefix replay descriptor changed")
                                q = args[0].view(4, layer.num_heads, layer.head_size)
                                k = args[1].view(4, layer.num_kv_heads, layer.head_size)
                                v = args[2].view(4, layer.num_kv_heads, layer.head_size_v)
                                original = output.view(4, layer.num_heads, layer.head_size_v)
                                explicit, cached = torch.empty_like(original), torch.empty_like(original)
                                kwargs = dict(
                                    q=q, kv_cache_dtype=impl.kv_cache_dtype, k_cache=keys, v_cache=values,
                                    b_loc=metadata.block_table, b_start_loc=metadata.query_start_loc,
                                    b_seq_len=metadata.seq_lens, max_seq_len=metadata.max_seq_len,
                                    max_input_len=metadata.max_query_len, k_scale=layer._k_scale,
                                    v_scale=layer._v_scale, sliding_window=impl.sliding_window[0],
                                    sm_scale=impl.scale, skip_decode=True, causal=metadata.causal,
                                )
                                context_attention_fwd(k=k, v=v, o=explicit, **kwargs)
                                if not torch.equal(original, explicit):
                                    raise ValueError("Qwen3.8 explicit K/V replay failed the stock output gate")
                                context_attention_fwd(k=None, v=None, o=cached, **kwargs)
                                one_query = q[focal_row:focal_row + 1]
                                paged = torch.empty_like(original[:1])
                                chunked_prefill_paged_decode(
                                    query=one_query, key=None, value=None, output=paged,
                                    kv_cache_dtype=impl.kv_cache_dtype, key_cache=keys, value_cache=values,
                                    block_table=metadata.block_table,
                                    query_start_loc=metadata.query_start_loc.new_tensor([0, 1]),
                                    seq_lens=metadata.seq_lens.new_tensor([needed]),
                                    max_seq_len=needed, max_query_len=1, k_scale=layer._k_scale,
                                    v_scale=layer._v_scale, sliding_window=impl.sliding_window[0],
                                    sm_scale=impl.scale, causal=True,
                                )
                                if impl.sliding_window[0] > 0:
                                    raise ValueError("Qwen3.8 prefix replay reference requires full causal history")
                                keys_fp8 = keys.view(impl.fp8_dtype)
                                values_fp8 = values.view(impl.fp8_dtype)
                                logical_keys = torch.stack([
                                    keys_fp8[blocks[i // block_size], :, :, i % block_size, :].reshape(
                                        impl.num_kv_heads, impl.head_size).float()
                                    for i in range(needed)]).cpu().double() * layer._k_scale.item()
                                logical_values = torch.stack([
                                    values_fp8[blocks[i // block_size], :, :, i % block_size].float()
                                    for i in range(needed)]).cpu().double() * layer._v_scale.item()
                                group = layer.num_heads // layer.num_kv_heads
                                logical_keys = logical_keys.repeat_interleave(group, dim=1)
                                logical_values = logical_values.repeat_interleave(group, dim=1)
                                scores = (one_query[0].cpu().double()[None] * logical_keys).sum(-1) * impl.scale
                                reference = (scores.softmax(dim=0)[..., None] * logical_values).sum(0)
                                norm = torch.linalg.vector_norm(reference)

                                def relative_error(row):
                                    if not norm.isfinite() or norm.item() == 0:
                                        raise ValueError("Qwen3.8 attention reference norm is invalid")
                                    return (torch.linalg.vector_norm(row.cpu().double() - reference) / norm).item()

                                frame["states"]["layer3_prefix_replay"] = {
                                    "focal_query_row": focal_row,
                                    "stock": digest(original[focal_row].contiguous()),
                                    "cache_backed": digest(cached[focal_row].contiguous()),
                                    "changed_words": int((original[focal_row].view(torch.int16)
                                                          != cached[focal_row].view(torch.int16)).sum().item()),
                                    "explicit_stock_exact": True,
                                    "paged": digest(paged[0].contiguous()),
                                    "fp64_relative_l2": {
                                        "stock_mtp": relative_error(original[focal_row]),
                                        "cache_backed_prefix": relative_error(cached[focal_row]),
                                        "paged": relative_error(paged[0]),
                                    },
                                }
""" + marker)
    if batch_paged_shadow:
        marker = '                                if impl.sliding_window[0] > 0:'
        extra = """                                if (q.dtype != torch.bfloat16 or original.dtype != torch.bfloat16
                                        or focal_row != 0 or needed != 15 or lengths != [18]
                                        or metadata.block_table.shape[0] != 1):
                                    raise ValueError("Batched paged shadow geometry changed")
                                lengths_by_row = metadata.seq_lens.new_tensor([15, 16, 17, 18])
                                starts = metadata.query_start_loc.new_tensor([0, 1, 2, 3, 4])
                                batch_out, serial_out = torch.empty_like(original), torch.empty_like(original)
                                paged_options = dict(
                                    key=None, value=None, kv_cache_dtype=impl.kv_cache_dtype,
                                    key_cache=keys, value_cache=values, max_query_len=1,
                                    k_scale=layer._k_scale, v_scale=layer._v_scale,
                                    sliding_window=impl.sliding_window[0], sm_scale=impl.scale,
                                    causal=True,
                                )
                                chunked_prefill_paged_decode(
                                    query=q, output=batch_out,
                                    block_table=metadata.block_table.repeat(4, 1),
                                    query_start_loc=starts, seq_lens=lengths_by_row,
                                    max_seq_len=18, **paged_options,
                                )
                                for row in range(4):
                                    chunked_prefill_paged_decode(
                                        query=q[row:row + 1], output=serial_out[row:row + 1],
                                        block_table=metadata.block_table,
                                        query_start_loc=starts[:2],
                                        seq_lens=lengths_by_row[row:row + 1],
                                        max_seq_len=15 + row, **paged_options,
                                    )
                                frame["states"]["layer3_batch_paged_shadow"] = {
                                    "causal_lengths": [15, 16, 17, 18],
                                    "batch_matches_serial": [
                                        digest(batch_out[row].contiguous()) == digest(serial_out[row].contiguous())
                                        for row in range(4)
                                    ],
                                    "focal_matches_paged": (digest(batch_out[0].contiguous())
                                                            == digest(paged[0].contiguous())),
                                }
"""
        if replacement.count(marker) != 1:
            raise ValueError("Batched paged shadow insertion anchor changed")
        replacement = replacement.replace(marker, extra + marker, 1)
    family_shadow = ""
    if family_replay:
        start_replay = replacement.index('                            if spans[1] - spans[0] == 4:')
        stop_replay = replacement.index('                        attention_rows[site] = {', start_replay)
        family_shadow = replacement[start_replay:stop_replay].replace(
            '"layer3_prefix_replay"', '"layer7_prefix_replay"', 1).replace(
            '"layer3_batch_paged_shadow"', '"layer7_batch_paged_shadow"', 1)
    if substitute_paged:
        if not prefix_replay:
            raise ValueError("Paged substitution requires the full shadow replay")
        marker = '                        attention_rows[site] = {'
        replacement = replacement.replace(marker, """                                candidate = frame["states"]["layer3_prefix_replay"]
                                expected = json.loads(Path("/ie026-attention-expect.json").read_text())
                                rank = str(torch.distributed.get_rank())
                                reference = expected[rank]
                                cache_evidence = frame["states"]["layer3_logical_kv"]
                                if (focal_row != reference["focal_query_row"]
                                        or fingerprints(args, attention_indices) != reference["inputs"]
                                        or cache_evidence != reference["cache"]
                                        or candidate["stock"] != reference["stock"]
                                        or candidate["paged"] != reference["paged"]):
                                    raise ValueError("Qwen3.8 paged substitution witness drifted")
                                replacement_output = output.clone()
                                replacement_output[focal_row].copy_(paged[0].reshape_as(output[focal_row]))
                                frame["states"]["layer3_paged_substitution"] = True
                                attention_rows[site] = {
                                    "inputs": fingerprints(args, attention_indices),
                                    "output": fingerprints(replacement_output, attention_indices),
                                }
                                return replacement_output
""" + marker)
    if family_substitute:
        start = replacement.index('                                candidate = frame["states"]["layer3_prefix_replay"]')
        return_line = '                                return replacement_output\n'
        end = replacement.index(return_line, start) + len(return_line)
        family_shadow += (replacement[start:end]
                          .replace("layer3_", "layer7_")
                          .replace("/ie026-attention-expect.json", "/ie026-layer7-expect.json")
                          .replace("attention_rows[site]", "rows[site]"))
    if family_toggle and not observe_family:
        raise ValueError("The family toggle requires the attention family observer")
    if observe_family:
        begin = "            yield\n            if 14 in frame[\"positions\"]:"
        if replacement.count(begin) != 1:
            raise ValueError("Qwen3.8 observer family insertion anchor changed")
        family_hooks = """            if 14 in frame["positions"]:
                family_rows = {}

                def observe_family_site(layer_index, site):
                    def capture(_module, args, output):
                        rows = family_rows[layer_index]
                        if site in rows:
                            raise ValueError("Qwen3.8 attention family site executed twice")
                        rows[site] = {
                            "inputs": fingerprints(args, attention_indices),
                            "output": fingerprints(output, attention_indices),
                        }
                    return capture

                for layer_index in (7, 11):
                    attention = modules[layer_index].self_attn
                    if type(attention).__name__ != "Qwen3NextAttention":
                        raise ValueError("Qwen3.8 attention family binding changed")
                    family_rows[layer_index] = {}
                    family_sites = dict(qkv=attention.qkv_proj, core=attention.attn,
                                        output=attention.o_proj)
                    for site, module in family_sites.items():
                        hook_handle = module.register_forward_hook(
                            observe_family_site(layer_index, site))
                        stack.callback(hook_handle.remove)
                frame["states"]["attention_family"] = family_rows
"""
        complete = """            yield
            if 14 in frame["positions"] and any(
                    set(rows) != {"qkv", "core", "output"} for rows in family_rows.values()):
                raise ValueError("Qwen3.8 attention family observer missed a site")
            if 14 in frame["positions"]:"""
        if family_cache:
            # Reuse the read-only portion of the authenticated layer-three
            # witness. The later shadow execution and substitution stay local
            # to layer three.
            start = '                        if site == "core":\n'
            end = '                            if spans[1] - spans[0] == 4:'
            cache_end = '                        attention_rows[site] = {'
            begin_cache = replacement.index(start)
            end_cache = replacement.index(end if prefix_replay else cache_end, begin_cache)
            cache_hook = replacement[begin_cache:end_cache].replace(
                start, '                        if layer_index == 7 and site == "core":\n', 1)
            cache_hook = cache_hook.replace('"layer3_logical_kv"', '"layer7_logical_kv"', 1)
            cache_hook += """                            frame["states"]["layer7_cache_geometry"] = {
                                "query_rows": spans[1] - spans[0],
                                "focal_local_row": focal_row - spans[0],
                                "sequence_length": lengths[0],
                            }
"""
            row_anchor = '                        rows[site] = {'
            if family_hooks.count(row_anchor) != 1:
                raise ValueError("Qwen3.8 family cache insertion anchor changed")
            family_hooks = family_hooks.replace(row_anchor, cache_hook + family_shadow + row_anchor, 1)
        if family_toggle:
            family_hooks = family_hooks.replace(
                '            if 14 in frame["positions"]:',
                '            family_enabled = (14 in frame["positions"] and\n'
                '                              Path("/ie026-capture/attention-family.enabled").is_file())\n'
                '            if family_enabled:',
                1,
            )
            complete = complete.replace('if 14 in frame["positions"] and any(',
                                        'if family_enabled and any(', 1)
        replacement = replacement.replace(begin, family_hooks + complete, 1)
    return source.replace(anchor, replacement)


def stage_batched_verifier(source, *, heldout_layers=()):
    """Stage the archived verifier or a focal-only successor at position 12."""
    if heldout_layers and (
        tuple(sorted(set(heldout_layers))) != heldout_layers
        or any(layer not in range(35, 64, 4) for layer in heldout_layers)
    ):
        raise ValueError("Unexpected held-out attention layer inventory")
    anchor = "            yield\n    finally:\n        ACTIVE.reset(handle)\n"
    if source.count(anchor) != 1:
        raise ValueError("Batched verifier observer binding changed")
    hook = """            intervene = 14 in frame["positions"]
            if intervene:
                if (frame["positions"] != [14] or indices != [0]
                        or set(modules) != set(range(64))
                        or torch.distributed.get_world_size() != 2):
                    raise ValueError("Batched verifier marker or model descriptor changed")
                from vllm.model_executor.layers.attention.attention import get_attention_context
                from vllm.v1.attention.ops.paged_attn import PagedAttention
                from vllm.v1.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode

                admitted = {}
                full_layers = tuple(range(3, 64, 4))

                def batched_attention(index):
                    def apply(core, args, output):
                        metadata, layer, kv_cache, _ = get_attention_context(core.layer_name)
                        if (str(index) in admitted or layer is not core
                                or type(layer.impl).__name__ != "RocmAttentionImpl"
                                or metadata.query_start_loc.tolist() != [0, 4]
                                or metadata.seq_lens.tolist() != [18]
                                or metadata.max_query_len != 4 or not metadata.causal
                                or metadata.block_table.shape[0] != 1
                                or len(args) != 3 or args[0].dtype != torch.bfloat16
                                or output.dtype != torch.bfloat16
                                or args[0].shape[0] != 4 or output.shape[0] != 4):
                            raise ValueError("Batched verifier attention geometry changed")
                        impl = layer.impl
                        keys, values = PagedAttention.split_kv_cache(kv_cache, impl.num_kv_heads, impl.head_size)
                        if (not impl.kv_cache_dtype.startswith("fp8") or impl.sinks is not None
                                or impl.alibi_slopes is not None or impl.sliding_window[0] > 0
                                or keys.element_size() != 1 or values.element_size() != 1
                                or values.shape[-1] != 2048 or keys.shape[-2] != 2048):
                            raise ValueError("Batched verifier cache descriptor changed")
                        query = args[0].view(4, layer.num_heads, layer.head_size)
                        result = torch.empty_like(output).view(4, layer.num_heads, layer.head_size_v)
                        chunked_prefill_paged_decode(
                            query=query, key=None, value=None, output=result,
                            kv_cache_dtype=impl.kv_cache_dtype, key_cache=keys, value_cache=values,
                            block_table=metadata.block_table.repeat(4, 1),
                            query_start_loc=metadata.query_start_loc.new_tensor([0, 1, 2, 3, 4]),
                            seq_lens=metadata.seq_lens.new_tensor([15, 16, 17, 18]),
                            max_seq_len=18, max_query_len=1,
                            k_scale=layer._k_scale, v_scale=layer._v_scale,
                            sliding_window=impl.sliding_window[0], sm_scale=impl.scale, causal=True,
                        )
                        admitted[str(index)] = {
                            "attention_inputs": fingerprints(args, indices),
                            "stock_outputs": fingerprints(output, [0, 1, 2, 3]),
                            "paged_outputs": fingerprints(result.reshape_as(output), [0, 1, 2, 3]),
                        }
                        return result.reshape_as(output)
                    return apply

                for index in full_layers:
                    attention = modules[index].self_attn
                    if type(attention).__name__ != "Qwen3NextAttention":
                        raise ValueError("Batched verifier attention layer inventory changed")
                    stack.callback(attention.attn.register_forward_hook(batched_attention(index)).remove)
            yield
            if intervene:
                if set(admitted) != {str(index) for index in full_layers}:
                    raise ValueError("Batched verifier missed a full-attention layer")
                frame["states"]["batched_paged_verifier"] = admitted
    finally:
        ACTIVE.reset(handle)
"""
    if heldout_layers:
        hook = hook.replace('14 in frame["positions"]', 'step == 1')
        hook = hook.replace(
            'frame["positions"] != [14] or indices != [0]',
            '[pos for _, pos in targets] != [12, 13, 14, 15] or indices != [0, 1, 2, 3]',
        )
        hook = hook.replace("tuple(range(3, 64, 4))", repr(heldout_layers))
        hook = hook.replace("metadata.seq_lens.tolist() != [18]", "metadata.seq_lens.tolist() != [16]")
        hook = hook.replace("new_tensor([15, 16, 17, 18])", "new_tensor([13, 14, 15, 16])")
        hook = hook.replace("max_seq_len=18", "max_seq_len=16")
        hook = hook.replace(
            "                        return result.reshape_as(output)",
            """                        replacement = output.clone()
                        replacement[0].copy_(result.reshape_as(output)[0])
                        if not torch.equal(replacement[1:], output[1:]):
                            raise ValueError("Held-out verifier changed peer rows")
                        admitted[str(index)]["peer_rows_exact"] = True
                        return replacement""",
        )
        hook = hook.replace(
            '                frame["states"]["batched_paged_verifier"] = admitted',
            """                rank = torch.distributed.get_rank()
                path = Path("/ie026-capture") / f"heldout-paged-family-rank{rank}.json"
                with path.open("x") as receipt:
                    json.dump({"rank": rank, "position": 12, "sites": admitted}, receipt)""",
        )
    return source.replace(anchor, hook, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--prefix-replay", action="store_true")
    parser.add_argument("--substitute-paged", action="store_true")
    parser.add_argument("--observe-family", action="store_true")
    parser.add_argument("--family-toggle", action="store_true")
    parser.add_argument("--family-cache", action="store_true")
    parser.add_argument("--family-replay", action="store_true")
    parser.add_argument("--family-substitute", action="store_true")
    parser.add_argument("--batch-paged-shadow", action="store_true")
    parser.add_argument("--batched-verifier", action="store_true")
    args = parser.parse_args()
    source = args.source.read_text()
    if args.batched_verifier:
        if any((args.cache, args.prefix_replay, args.substitute_paged, args.observe_family,
                args.family_toggle, args.family_cache, args.family_replay, args.family_substitute,
                args.batch_paged_shadow)):
            parser.error("Batched verifier is independent of the shadow and focal substitutions")
        edited = stage_batched_verifier(source)
    else:
        edited = stage(source, cache=args.cache, prefix_replay=args.prefix_replay,
                       substitute_paged=args.substitute_paged,
                       observe_family=args.observe_family, family_toggle=args.family_toggle,
                       family_cache=args.family_cache, family_replay=args.family_replay,
                       family_substitute=args.family_substitute, batch_paged_shadow=args.batch_paged_shadow)
    compile(edited, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(edited)
