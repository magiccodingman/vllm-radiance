"""Add passive layer-three attention receipts to the sealed position-17 pair."""

import argparse
import hashlib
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


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(role, root, verifier_manifest, cache_replay=False):
    source_name, expected = SOURCES[role]
    source = root.parent / source_name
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
    patched = once(boundary.read_text(), anchor, hooks + anchor)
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
    print(stage(**vars(parser.parse_args())))
