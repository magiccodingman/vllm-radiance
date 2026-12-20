"""Add passive layer-three attention receipts to the sealed position-17 pair."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from stage_qwen38_pos15_raw import once


SOURCES = {
    "control": (
        "ie026-q38-band-failure-PhiYM2ZR-target",
        "af9f67f88541e3f4db5f0f6717f0bf72869c9b9b66667decc98a7684172f0f67",
    ),
    "mtp": ("ie026-q38-packet1720-mtp-G8kx27VZ", None),
}

ATTENTION_HOOKS = '''
            expected_packet = [17] if role == "control" else [17, 18, 19, 20]
            if packet == expected_packet:
                layer, = (module for name, module in runner.model.named_modules()
                          if (match := LAYER.search(name)) and int(match[1]) == 3
                          and "DecoderLayer" in type(module).__name__)
                attention = layer.self_attn
                if type(attention).__name__ != "Qwen3NextAttention":
                    raise ValueError("committed attention descriptor changed")
                stages = {}

                def attention_tap(site):
                    def record(_module, args, output):
                        if site in stages:
                            raise ValueError("duplicate committed attention tap")
                        stages[site] = dict(inputs=fingerprints(args, [0]),
                                            output=fingerprints(output, [0]))
                        if site == "output":
                            if list(stages) != ["qkv", "core", "output"]:
                                raise ValueError("incomplete committed attention stages")
                            path = folder / f"attention17-rank{rank}.jsonl"
                            payload = json.dumps(dict(rank=rank, role=role,
                                                      packet=packet, stages=stages)) + "\\n"
                            if len(payload) > 8192 or (path.exists() and path.stat().st_size > 32768):
                                raise ValueError("committed attention receipt exceeds bound")
                            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                            with os.fdopen(fd, "a") as stream:
                                stream.write(payload)
                    return record

                for site, module in (("qkv", attention.qkv_proj), ("core", attention.attn),
                                     ("output", attention.o_proj)):
                    stack.callback(module.register_forward_hook(attention_tap(site)).remove)
'''


CACHE_HOOK = """
                        if site == "core":
                            from vllm.model_executor.layers.attention.attention import get_attention_context
                            from vllm.v1.attention.ops.paged_attn import PagedAttention
                            from vllm.v1.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode

                            metadata, descriptor, cache, _ = get_attention_context(_module.layer_name)
                            n = len(packet)
                            end = 17 + n
                            impl = _module.impl
                            if (descriptor is not _module
                                    or type(impl).__name__ != "RocmAttentionImpl"
                                    or metadata.query_start_loc.tolist() != [0, n]
                                    or metadata.seq_lens.tolist() != [end]
                                    or metadata.max_query_len != n or not metadata.causal
                                    or metadata.block_table.shape[0] != 1
                                    or len(args) != 3 or args[0].dtype != torch.bfloat16
                                    or output.dtype != torch.bfloat16
                                    or args[0].shape[0] != n or output.shape[0] != n
                                    or not impl.kv_cache_dtype.startswith("fp8")
                                    or impl.alibi_slopes is not None or impl.sinks is not None
                                    or impl.sliding_window[0] > 0):
                                raise ValueError("committed replay attention descriptor changed")
                            keys, values = PagedAttention.split_kv_cache(
                                cache, impl.num_kv_heads, impl.head_size)
                            if (keys.element_size() != 1 or values.element_size() != 1
                                    or keys.shape[-2] != 2048 or values.shape[-1] != 2048):
                                raise ValueError("committed replay FP8 cache layout changed")
                            page = int(metadata.block_table[0, 0])
                            if not 0 <= page < min(len(keys), len(values)):
                                raise ValueError("committed replay invalid cache page")
                            query = args[0].view(n, _module.num_heads, _module.head_size)
                            result = torch.empty_like(output).view(n, _module.num_heads, _module.head_size_v)
                            chunked_prefill_paged_decode(
                                query=query, key=None, value=None, output=result,
                                kv_cache_dtype=impl.kv_cache_dtype, key_cache=keys, value_cache=values,
                                block_table=metadata.block_table.repeat(n, 1),
                                query_start_loc=metadata.query_start_loc.new_tensor(list(range(n + 1))),
                                seq_lens=metadata.seq_lens.new_tensor(list(range(18, end + 1))),
                                max_seq_len=end, max_query_len=1,
                                k_scale=_module._k_scale, v_scale=_module._v_scale,
                                sliding_window=impl.sliding_window[0], sm_scale=impl.scale, causal=True,
                            )
                            stages[site]["cache"] = dict(
                                length=18, scales=[_module._k_scale.item(), _module._v_scale.item()],
                                keys=digest(keys.view(torch.uint8)[page, :, :, :18, :].contiguous()),
                                values=digest(values.view(torch.uint8)[page, :, :, :18].contiguous()),
                            )
                            stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])
"""


def family_hooks(hooks):
    """Reuse the qualified paged operator across the verified layer inventory."""
    begin = hooks.index('                layer, =')
    end = hooks.index('                    def record', begin)
    hooks = hooks[:begin] + """                full_layers = tuple(range(3, 64, 4))
                inventory = {int(match[1]): module for name, module in runner.model.named_modules()
                             if (match := LAYER.search(name))
                             and "DecoderLayer" in type(module).__name__}
                if set(inventory) != set(range(64)):
                    raise ValueError("committed attention family inventory changed")

                def attention_tap(site, layer_index, stages):
""" + hooks[end:]
    hooks = once(
        hooks,
        'if role != "mtp" or stages[site] != CAUSAL_ATTENTION17[rank]:',
        'if role != "mtp" or (layer_index == 3 and stages[site] != CAUSAL_ATTENTION17[rank]):',
    )
    begin = hooks.index('                                replacement = output.clone()')
    end = hooks.index('                        if site == "output":', begin)
    hooks = hooks[:begin] + """                                replacement = result.reshape_as(output)
                                stages[site]["causal"] = {
                                    "stock_rows": fingerprints(output, list(range(n))),
                                    "applied_rows": fingerprints(replacement, list(range(n))),
                                }
                                return replacement
""" + hooks[end:]
    hooks = once(hooks, 'f"attention17-rank{rank}.jsonl"', 'f"attention17-family-rank{rank}.jsonl"')
    hooks = once(hooks, 'packet=packet, stages=stages', 'packet=packet, layer=layer_index, stages=stages')
    hooks = once(hooks, 'path.stat().st_size > 32768', 'path.stat().st_size > 131072')
    begin = hooks.index('                for site, module in')
    return hooks[:begin] + """                for layer_index in full_layers:
                    attention = inventory[layer_index].self_attn
                    if type(attention).__name__ != "Qwen3NextAttention":
                        raise ValueError("committed attention family descriptor changed")
                    stages = {}
                    for site, module in (("qkv", attention.qkv_proj), ("core", attention.attn),
                                         ("output", attention.o_proj)):
                        tap = attention_tap(site, layer_index, stages)
                        stack.callback(module.register_forward_hook(tap).remove)
"""


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(role, root, verifier_manifest, cache_replay=False, causal_reference=None, family=False,
          start=17, source=None):
    if start != 17 and (source is None or family != (causal_reference is not None)):
        raise ValueError("successor attention requires a sealed source and qualified family evidence for apply")
    if family and not (role == "mtp" and cache_replay and causal_reference is not None):
        raise ValueError("family probe requires the authenticated causal verifier")
    source_name, expected = SOURCES[role]
    if source is None:
        source = root.parent / source_name
    else:
        expected = verifier_manifest
    manifest = source / "target/inputs.sha256"
    if checksum(manifest) != (expected or verifier_manifest):
        raise ValueError("unexpected predecessor manifest")
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    root.mkdir(mode=0o700)
    for name in ("target", "gate"):
        shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("run.sh", "stream.py"):
        shutil.copy2(source / name, root / name)
    (root / f"capture/{role}").mkdir(parents=True, mode=0o700)
    boundary = root / "target/ie026_gdn_boundary.py"
    anchor = '            yield\n        if (\n            set(f["layers"]) != set(range(64))'
    hooks = ATTENTION_HOOKS
    if cache_replay:
        site_anchor = '                        if site == "output":'
        hooks = once(hooks, site_anchor, CACHE_HOOK + site_anchor)
    hook_source = boundary.read_text()
    if causal_reference is not None:
        if role != "mtp" or not cache_replay:
            raise ValueError("causal probe requires the verifier cache shadow")
        pair = causal_reference.with_name(causal_reference.name.removesuffix("-mtp"))
        receipt_name = "grade-fidelity.log" if start == 17 else "grade.log"
        graded = json.loads((pair / receipt_name).read_bytes())
        if [row["rank"] for row in graded] != [0, 1] or any(
            not all(row["fp8_cache"].values()) or not all(row["paged_replay"].values())
            for row in graded
        ):
            raise ValueError("causal replay lacks paired cache qualification")
        refs = {}
        for rank in (0, 1):
            path = causal_reference / f"capture/mtp/attention{start}-rank{rank}.jsonl"
            receipt = json.loads(path.read_bytes())
            if (receipt["rank"], receipt["role"], receipt["packet"]) != (rank, "mtp", list(range(start, start + 4))):
                raise ValueError("wrong causal reference descriptor")
            refs[rank] = receipt["stages"]["core"]
        hook_source += f"\nCAUSAL_ATTENTION{start} = {refs!r}\n"
        hooks = once(
            hooks,
            '                            stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])',
            """                            stages[site]["paged"] = fingerprints(result.reshape_as(output), [0])
                            if (folder / "causal-attention17").is_file():
                                if role != "mtp" or stages[site] != CAUSAL_ATTENTION17[rank]:
                                    raise ValueError("causal attention operands or replay changed")
                                replacement = output.clone()
                                replacement[0].copy_(result.reshape_as(output)[0])
                                stages[site]["causal"] = {
                                    "applied": fingerprints(replacement, [0]),
                                    "peer_rows_exact": fingerprints(replacement, [1, 2, 3])
                                    == fingerprints(output, [1, 2, 3]),
                                }
                                if not stages[site]["causal"]["peer_rows_exact"]:
                                    raise ValueError("causal substitution altered peer rows")
                                return replacement
""".rstrip(),
        )
        if start == 17:
            gate = root / "gate/check_qwen38_position15_wire.py"
            gate.write_text(once(
                gate.read_text(),
                '        for arm in ("before", *middle, "after"):',
                """        candidate = output.parent / "capture" / mode / "causal-attention17"
        if not first_on or candidate.exists():
            raise ValueError("causal probe requires a fresh first-marked worker")
        for arm in ("before", "causal", "after"):
""".rstrip(),
            ).replace(
                'if arm == "on":\n                toggle.touch(exist_ok=False)',
                'if arm in ("on", "causal"):\n                toggle.touch(exist_ok=False)\n'
                '            if arm == "causal":\n                candidate.touch(exist_ok=False)',
            ).replace(
                'if arm == "on":\n                    toggle.unlink()',
                'if arm in ("on", "causal"):\n                    toggle.unlink()\n'
                '                if arm == "causal":\n                    candidate.unlink()',
            ).replace(
                '            valid = (',
                '            if arm == "causal":\n'
                '                expected = observed\n'
                '            valid = (',
            ))
    if family:
        hooks = family_hooks(hooks)
    if start != 17:
        hooks = (hooks.replace('[17] if role == "control" else [17, 18, 19, 20]',
                               f'[{start}] if role == "control" else {list(range(start, start + 4))}')
                 .replace("end = 17 + n", f"end = {start} + n")
                 .replace("range(18, end", f"range({start + 1}, end")
                 .replace("length=18,", f"length={start + 1},")
                 .replace(":18", f":{start + 1}")
                 .replace("attention17-", f"attention{start}-")
                 .replace("CAUSAL_ATTENTION17", f"CAUSAL_ATTENTION{start}"))
    patched = once(hook_source, anchor, hooks + anchor)
    compile(patched, str(boundary), "exec")
    entries = []
    for line in manifest.read_text().splitlines():
        _, raw_path = line.split("  ", 1)
        path = Path(raw_path)
        if path.is_relative_to(source):
            destination = root / path.relative_to(source)
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
            path = destination
        entries.append(path)
    if boundary not in entries:
        raise ValueError("attention observer is outside the sealed inputs")
    if causal_reference is not None and start == 17:
        compile(gate.read_text(), str(gate), "exec")
        if gate not in entries:
            entries.append(gate)
    boundary.write_text(patched)
    local_manifest = root / "target/inputs.sha256"
    local_manifest.write_text("".join(f"{checksum(path)}  {path}\n" for path in entries))
    subprocess.run(["sha256sum", "--check", "--quiet", local_manifest], check=True)
    return checksum(local_manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=SOURCES)
    parser.add_argument("root", type=Path)
    parser.add_argument("verifier_manifest")
    parser.add_argument("--cache-replay", action="store_true")
    parser.add_argument("--causal-reference", type=Path)
    parser.add_argument("--family", action="store_true")
    parser.add_argument("--start", type=int, choices=(17, 21), default=17)
    parser.add_argument("--source", type=Path)
    print(stage(**vars(parser.parse_args())))
