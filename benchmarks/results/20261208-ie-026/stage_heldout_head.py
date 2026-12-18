from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

old, new = map(Path, sys.argv[1:3])
heldout_task = None
if sys.argv[3:4] == ["--forced-stock-mode-bracket"] and sys.argv[-2] == "--heldout-task":
    heldout_task = sys.argv[-1]
    del sys.argv[-2:]
gdn_out = sys.argv[3:] == ["--stock-dictionary-gdn-out"]
gdn = gdn_out or sys.argv[3:] == ["--stock-dictionary-gdn"]
dictionary = gdn or sys.argv[3:] in (["--stock-dictionary"], ["--stock-dictionary-frontier"])
certificate = Path(sys.argv[3]) if len(sys.argv) == 4 and not dictionary else None
owner = new.stat().st_uid, new.stat().st_gid
records = []
for line in (old / "target/inputs.sha256").read_text().splitlines():
    source = Path(line.split("  ", 1)[1])
    destination = new / source.relative_to(old)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    os.chown(destination, source.stat().st_uid, source.stat().st_gid)
    records.append(destination)

def edit(relative, old_text, new_text):
    path = new / relative
    source = path.read_text()
    if source.count(old_text) != 1:
        raise ValueError(f"unexpected anchor in {relative}: {old_text!r}")
    updated = source.replace(old_text, new_text)
    if path.suffix == ".py":
        compile(updated, str(path), "exec")
    path.write_text(updated)

for relative in ("run.sh", "target/launch.sh"):
    path = new / relative
    path.write_text(path.read_text().replace(old.name, new.name))

HC_CAUSAL_OBSERVER = """def apply_dictionary_hc(inputs, weight, output):
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return output
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return output
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step, rows = (packet[k] for k in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    manifest = (root / "hc0-reference.manifest").read_bytes()
    if len(manifest) > 8192 or hashlib.sha256(manifest).hexdigest() != (root / "hc0-reference.seal").read_text():
        raise ValueError("HC causal manifest failed authentication")
    cell = json.loads(manifest)[str(rank)]
    ids = _PACKET_ARENA[step, 0, start:stop].tolist()
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    witness = dict(positions=[46, 47, 48, 49], input_hmac=_token_hmac(key, ids),
                   proposal_hmac=packet["proposal_hmac"][slot], seed_hmac=_token_hmac(key, ids[:1]))
    if (witness != cell["witness"] or inputs.shape != (rows, 8192)
            or weight.shape != (272, 8192) or output.shape != (rows, 272)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))
            or digest(inputs[start:stop]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(output[start:stop]) != cell["stock_by_step"][str(step)]):
        raise ValueError("HC causal operand, stock result, or witness changed")
    raw = (root / f"hc0-rank-{rank}.raw").read_bytes()
    if len(raw) != 4 * 272 * 2 or hashlib.sha256(raw).hexdigest() != cell["exact_sha256"]:
        raise ValueError("HC exact packed rows failed authentication")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 272)
    effective = output.clone()
    effective[start + 3, :256].copy_(exact[3, :256].to(output.device))
    if (not torch.equal(effective[:start + 3], output[:start + 3])
            or not torch.equal(effective[start + 4:], output[start + 4:])
            or not torch.equal(effective[:, 256:], output[:, 256:])):
        raise ValueError("HC causal intervention changed a peer or injection/padding")
    receipt = dict(rank=rank, step=step, slot=slot, rows=rows, position=49,
                   exact_sha256=cell["exact_sha256"], preserved_rows_and_injection=True,
                   effective_sha256=digest(effective[start:stop]))
    with (root / f"dictionary-hc-causal-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(receipt, stream)
    return effective


"""

live_family_sites = {
    "--dictionary-computed-late-family": ((35, "qkv"), (37, "qkvz"), (38, "qkvz"), (39, "qkv")),
    "--dictionary-computed-block29-family": ((28, "qkvz"), (29, "qkvz"), (30, "qkvz"),
                                             (35, "qkv"), (37, "qkvz"), (38, "qkvz"), (39, "qkv")),
}
repacked = len(sys.argv) == 5 and sys.argv[3] == "--dictionary-repacked-family"
computed_writer = repacked or sys.argv[3:] == ["--dictionary-computed-block29-writer"]
if computed_writer or (len(sys.argv) == 4 and sys.argv[3] in live_family_sites):
    sites = live_family_sites["--dictionary-computed-block29-family" if computed_writer else sys.argv[3]]
    if repacked:
        sites += ((32, "qkvz"), (33, "qkvz"))
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN5_AUTHENTICATED_WEIGHT = {}',
         '_DICTIONARY_GDN5_AUTHENTICATED_WEIGHT = {}\n_DICTIONARY_LATE_PREPARED = {}')
    edit(path,
         '    result[start:stop].copy_(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, width))',
         f"""    computed = (layer, kind) in {sites!r}
    if computed:
        from bf16_experimental_backend import PreparedProjection
        from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

        if key not in _DICTIONARY_LATE_PREPARED:
            descriptor = Descriptor(CertifiedArithmetic.STAGED, width, input_width,
                                    fallback_capacity=4 * width // 8)
            if descriptor.workspace_bytes(4) > 64 * 1024**2:
                raise ValueError("late projection exceeds its workspace budget")
            _DICTIONARY_LATE_PREPARED[key] = PreparedProjection(descriptor, weight, 4)
        focal = _DICTIONARY_LATE_PREPARED[key].run(inputs[start:stop].contiguous())
        if digest(focal) != cell["canonical_sha256"]:
            raise ValueError(f"live exact projection differs at {{layer}}/{{kind}}/rank {{rank}}")
    else:
        focal = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, width)
    result[start:stop].copy_(focal)""")
    edit(path, 'canonical_sha256=cell["canonical_sha256"], stock_sha256=stock_hash), stream)',
         'canonical_sha256=cell["canonical_sha256"], stock_sha256=stock_hash,\n'
         '                       computed_from_live_operands=computed), stream)')
    if computed_writer:
        model = "target/qwen_gdn_linear_attn.py"
        edit(model,
             'hidden_states, projected_states_qkvz, family="writer-gdn29")',
             'hidden_states, projected_states_qkvz, family="writer-gdn29", weight=self.in_proj_qkvz.weight)')
        edit(path, 'def apply_dictionary_writer_gdn5(inputs, stock, *, family="writer-gdn5"):',
             'def apply_dictionary_writer_gdn5(inputs, stock, *, family="writer-gdn5", weight=None):')
        edit(path, '    replacement = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(-1, width).to(stock.device)\n    indices = [start + position - 44 for position in positions]',
             """    offsets = [position - 44 for position in positions]
    indices = [start + offset for offset in offsets]
    if family == "writer-gdn29":
        from bf16_experimental_backend import PreparedProjection
        from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

        key = (29, "qkvz", rank)
        weight_key = (weight.data_ptr(), weight.stride(), cell["weight_sha256"])
        identity = _DICTIONARY_GDN5_AUTHENTICATED_WEIGHT.get(key)
        if identity is None:
            fingerprint = hashlib.sha256()
            for chunk in weight.split(128):
                fingerprint.update(chunk.detach().cpu().contiguous().view(torch.uint8).numpy())
            if fingerprint.hexdigest() != cell["weight_sha256"]:
                raise ValueError("live Block 29 writer weight differs from the checkpoint")
            _DICTIONARY_GDN5_AUTHENTICATED_WEIGHT[key] = weight_key
        elif identity != weight_key:
            raise ValueError("live Block 29 writer weight storage changed")
        if key not in _DICTIONARY_LATE_PREPARED:
            descriptor = Descriptor(CertifiedArithmetic.STAGED, width, 2048,
                                    fallback_capacity=4 * width // 8)
            if descriptor.workspace_bytes(4) > 64 * 1024**2:
                raise ValueError("live writer exceeds its workspace budget")
            _DICTIONARY_LATE_PREPARED[key] = PreparedProjection(descriptor, weight, 4)
        replacement = _DICTIONARY_LATE_PREPARED[key].run(inputs[start:stop].contiguous())[offsets]
        if digest(replacement) != cell["canonical_sha256"]:
            raise ValueError(f"live Block 29 writer differs from the reference on rank {rank}")
    else:
        replacement = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(-1, width).to(stock.device)""")
        edit(path, 'canonical_sha256=cell["canonical_sha256"], peers_exact=True), stream)\n    return result\n\n\ndef capture_dictionary_gdn_producer',
             'canonical_sha256=cell["canonical_sha256"], peers_exact=True,\n'
             '                       computed_from_live_operands=family == "writer-gdn29"), stream)\n'
             '    return result\n\n\ndef capture_dictionary_gdn_producer')
    if repacked:
        prefix = Path(sys.argv[4])
        for name in ("bf16_experimental_backend.py", "bf16_certified_digit_pipeline.py"):
            dest = new / "gate" / name
            shutil.copy2(prefix / name, dest)
            records.append(dest)
            anchor = ' -v "$context/../gate/successor_gdn_staged_holdout.py:'
            edit("target/launch.sh", anchor,
                 f' -v "$context/../gate/{name}:/usr/local/lib/python3.14/dist-packages/{name}:ro" \\\n' + anchor)
        edit(path, '_DICTIONARY_LATE_PREPARED = {}', """_DICTIONARY_LATE_PREPARED = {}


def _dictionary_shared_projection(weight, focal, identity):
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    width, inner = weight.shape
    key = (weight.device, width, inner)
    if key not in _DICTIONARY_LATE_PREPARED:
        descriptor = Descriptor(CertifiedArithmetic.STAGED, width, inner,
                                fallback_capacity=4 * width // 8)
        if descriptor.workspace_bytes(4) > 64 * 1024**2:
            raise ValueError("shared projection exceeds its workspace budget")
        plan = PreparedProjection(descriptor, weight, 4)
    else:
        plan, previous = _DICTIONARY_LATE_PREPARED[key]
        if previous != identity:
            plan.repack_weights(weight)
    _DICTIONARY_LATE_PREPARED[key] = plan, identity
    return plan.run(focal.contiguous())
""")
        reader_start = """        from bf16_experimental_backend import PreparedProjection
        from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

        if key not in _DICTIONARY_LATE_PREPARED:
            descriptor = Descriptor(CertifiedArithmetic.STAGED, width, input_width,
                                    fallback_capacity=4 * width // 8)
            if descriptor.workspace_bytes(4) > 64 * 1024**2:
                raise ValueError("late projection exceeds its workspace budget")
            _DICTIONARY_LATE_PREPARED[key] = PreparedProjection(descriptor, weight, 4)
        focal = _DICTIONARY_LATE_PREPARED[key].run(inputs[start:stop].contiguous())"""
        edit(path, reader_start,
             '        focal = _dictionary_shared_projection(weight, inputs[start:stop], weight_key)')
        writer_start = """        if key not in _DICTIONARY_LATE_PREPARED:
            descriptor = Descriptor(CertifiedArithmetic.STAGED, width, 2048,
                                    fallback_capacity=4 * width // 8)
            if descriptor.workspace_bytes(4) > 64 * 1024**2:
                raise ValueError("live writer exceeds its workspace budget")
            _DICTIONARY_LATE_PREPARED[key] = PreparedProjection(descriptor, weight, 4)
        replacement = _DICTIONARY_LATE_PREPARED[key].run(inputs[start:stop].contiguous())[offsets]"""
        edit(path, writer_start,
             '        replacement = _dictionary_shared_projection(weight, inputs[start:stop], weight_key)[offsets]')
        edit(path, """    if family == "writer-gdn29":
        from bf16_experimental_backend import PreparedProjection
        from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

        key = (29, "qkvz", rank)""",
             """    if family == "writer-gdn29":
        key = (29, "qkvz", rank)""")
        edit(path, 'computed_from_live_operands=computed), stream)',
             'computed_from_live_operands=computed, shared_workspace=computed), stream)')
elif sys.argv[3:] == ["--dictionary-block-twenty-two-frontier"]:
    edit("gate/radiance_grouped_observer.py",
         '"gdn21.", "layer21.", "mlp21."))):',
         '"gdn21.", "layer21.", "mlp21.", "layer22.", "gdn22."))):')
elif sys.argv[3:] == ["--dictionary-block-twenty-two-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN21_STREAMED = {}',
         '_DICTIONARY_GDN21_STREAMED = {}\n_DICTIONARY_GDN22_STREAMED = {}\n_DICTIONARY_GDN22_WRITERS = set()')
    edit(path, '"writer-gdn20", "writer-gdn20-out")\n    if writer:',
         '"writer-gdn20", "writer-gdn20-out", "writer-gdn22")\n    if writer:')
    edit(path, '"writer-gdn20", "writer-gdn20-out"):\n        shapes',
         '"writer-gdn20", "writer-gdn20-out", "gdn22", "writer-gdn22"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN21_STREAMED, 4',
         '        registry, limit = _DICTIONARY_GDN21_STREAMED, 4\n'
         '    if family == "gdn22":\n        registry, limit = _DICTIONARY_GDN22_STREAMED, 4')
    edit(path, '"gdn20", "gdn21") else 56 * 1024',
         '"gdn20", "gdn21", "gdn22") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN21_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN21_WRITERS, 4\n'
         '        if family == "writer-gdn22":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN22_WRITERS, 4')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '                capture_gdn_operands(22, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)'
    edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                for family in ("gdn22", "writer-gdn22"):
                    capture_dictionary_mlp6(
                        "qkvz", hidden_states, self.in_proj_qkvz.weight,
                        projected_states_qkvz, family=family)
""".rstrip())
elif len(sys.argv) == 5 and sys.argv[3] in (
        "--dictionary-block-twenty-two-reader", "--dictionary-block-twenty-three-reader",
        "--dictionary-block-twenty-three-output", "--dictionary-block-twenty-six-hc",
        "--dictionary-block-twenty-six-reader", "--dictionary-block-twenty-six-output",
        "--dictionary-block-twenty-seven-reader", "--dictionary-block-twenty-seven-output",
        "--dictionary-block-twenty-eight-reader", "--dictionary-block-twenty-nine-reader",
        "--dictionary-block-thirty-reader", "--dictionary-block-thirty-output",
        "--dictionary-block-thirty-two-reader", "--dictionary-block-thirty-three-reader",
        "--dictionary-block-thirty-five-reader", "--dictionary-block-thirty-seven-reader",
        "--dictionary-block-thirty-eight-reader", "--dictionary-block-thirty-eight-output",
        "--dictionary-block-thirty-nine-reader", "--dictionary-block-thirty-nine-output"):
    layer, kind, width = {
        "--dictionary-block-twenty-two-reader": (22, "qkvz", 6144),
        "--dictionary-block-twenty-three-reader": (23, "qkv", 4608),
        "--dictionary-block-twenty-three-output": (23, "out", 2048),
        "--dictionary-block-twenty-six-hc": (26, "hc-down", 272),
        "--dictionary-block-twenty-six-reader": (26, "qkvz", 6144),
        "--dictionary-block-twenty-six-output": (26, "out", 2048),
        "--dictionary-block-twenty-seven-reader": (27, "qkv", 4608),
        "--dictionary-block-twenty-seven-output": (27, "out", 2048),
        "--dictionary-block-twenty-eight-reader": (28, "qkvz", 6144),
        "--dictionary-block-twenty-nine-reader": (29, "qkvz", 6144),
        "--dictionary-block-thirty-reader": (30, "qkvz", 6144),
        "--dictionary-block-thirty-output": (30, "out", 2048),
        "--dictionary-block-thirty-two-reader": (32, "qkvz", 6144),
        "--dictionary-block-thirty-three-reader": (33, "qkvz", 6144),
        "--dictionary-block-thirty-five-reader": (35, "qkv", 4608),
        "--dictionary-block-thirty-seven-reader": (37, "qkvz", 6144),
        "--dictionary-block-thirty-eight-reader": (38, "qkvz", 6144),
        "--dictionary-block-thirty-eight-output": (38, "out", 2048),
        "--dictionary-block-thirty-nine-reader": (39, "qkv", 4608),
        "--dictionary-block-thirty-nine-output": (39, "out", 2048),
    }[sys.argv[3]]
    plan = Path(sys.argv[4])
    observer = new / "observer/panel-1"
    names = []
    ranks = (0,) if kind == "out" and layer in (38, 39) else (0, 1)
    for rank in ranks:
        prefix = f"block{layer}-{kind}-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != 4 * width * 2
                or (cell["rank"], cell["positions"]) != (rank, [46, 47, 48, 49])
                or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError(f"Block {layer} reader plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = observer / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = {
        "qkvz": {
            22: '"block21-qkvz-rank1.seal",',
            26: '"block26-hc-down-rank1.seal",',
            28: '"block27-out-rank1.seal",',
            29: '"block28-qkvz-rank1.seal",',
            30: '"block29-qkvz-rank1.seal",',
            32: '"block30-qkvz-rank1.seal",',
            33: '"block32-qkvz-rank1.seal",',
            37: '"block35-qkv-rank1.seal",',
            38: '"block37-qkvz-rank1.seal",',
        }.get(layer),
        "qkv": {
            23: '"block22-qkvz-rank1.seal",',
            27: '"block26-out-rank1.seal",',
            35: '"block33-qkvz-rank1.seal",',
            39: '"block38-out-rank0.seal",',
        }.get(layer),
        "out": {
            23: '"block23-qkv-rank1.seal",',
            26: '"block26-qkvz-rank1.seal",',
            27: '"block27-qkv-rank1.seal",',
            30: '"block30-qkvz-rank1.seal",',
            38: '"block38-qkvz-rank1.seal",',
            39: '"block39-qkv-rank1.seal",',
        }.get(layer),
        "hc-down": '"block23-out-rank1.seal",',
    }[kind]
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    if kind == "hc-down":
        if not all(json.loads((plan / f"block26-hc-down-rank{rank}.manifest").read_text())[
                "changed_positions"] == [49] for rank in (0, 1)):
            raise ValueError("Block 26 HC replay requires a position-49-only plan")
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(23, "out")):', '(23, "out"), (26, "hc-down")):')
        edit(path, 'if layer == 8 and kind == "hc-down" and',
             'if layer in (8, 26) and kind == "hc-down" and')
        anchor = '                    down_and_injection, family="hc26")'
        edit("target/hyperconnection.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                down_and_injection = apply_dictionary_gdn5_qkvz(
                    xn, self.input_mix_weight_down_block_inject.weight,
                    down_and_injection, layer=26, kind="hc-down")
""".rstrip())
    elif (layer, kind) == (39, "out"):
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(39, "qkv")):', '(39, "qkv"), (39, "out")):')
        edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    "frontier39.residual", "frontier39.block", "frontier39.injection",
    "qsa39.input", "qsa39.raw-qkv",
""".rstrip())
        edit(path, 'for layer in range(37)\n      for kind in ("residual", "block", "injection"))',
             'for layer in range(39)\n      for kind in ("residual", "block", "injection"))')
        edit(path, '_DICTIONARY_QSA39_STREAMED = {}',
             '_DICTIONARY_QSA39_STREAMED = {}\n_DICTIONARY_QSA39_WRITERS = set()')
        edit(path, '"writer-gdn34-out", "writer-gdn37", "writer-gdn36")\n    if writer:',
             '"writer-gdn34-out", "writer-gdn37", "writer-gdn36", "writer-qsa39")\n    if writer:')
        edit(path, '            writer_frames, writer_limit = _DICTIONARY_QSA35_WRITERS, 8',
             '            writer_frames, writer_limit = _DICTIONARY_QSA35_WRITERS, 8\n'
             '        if family == "writer-qsa39":\n'
             '            writer_frames, writer_limit = _DICTIONARY_QSA39_WRITERS, 4')
        anchor = '                    capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="qsa39")'
        edit("target/qsa.py", anchor, anchor + """
                    capture_dictionary_mlp6(
                        "qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa39")
""".rstrip())
        anchor = '                        capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa39")'
        edit("target/linear.py", anchor, anchor + """

                        from vllm.v1.worker.gpu.radiance_grouped_observer import (
                            apply_dictionary_gdn5_qkvz,
                            dictionary_mlp6_target_rank,
                        )

                        if dictionary_mlp6_target_rank() == 0:
                            output_parallel = apply_dictionary_gdn5_qkvz(
                                input_parallel, self.weight, output_parallel, layer=39, kind="out")
""".rstrip())
        anchor = '            if layer_idx < 37:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier'
        edit("target/qwen4-model.py", anchor, anchor.replace("layer_idx < 37", "layer_idx < 39"))
    elif layer == 39:
        edit("gate/radiance_grouped_observer.py", '(38, "out")):', '(38, "out"), (39, "qkv")):')
        anchor = '                    qkv = replay_prepared_qsa39(hidden_states, self.qkv_proj.weight, qkv)'
        edit("target/qsa.py", anchor, anchor + """

                    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                    qkv = apply_dictionary_gdn5_qkvz(
                        hidden_states, self.qkv_proj.weight, qkv, layer=39, kind="qkv")
""".rstrip())
    elif (layer, kind) == (38, "out"):
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(38, "qkvz")):', '(38, "qkvz"), (38, "out")):')
        edit(path, '"frontier38.", "gdn38.", "layer38."))):',
             '"frontier38.", "gdn38.", "layer38.", "frontier39.", "qsa39.", "layer39.", "exit.38."))):')
        anchor = '                        output_parallel = replay_gdn38_output(input_parallel, output_parallel)'
        edit("target/linear.py", anchor, anchor + """

                        from vllm.v1.worker.gpu.radiance_grouped_observer import (
                            apply_dictionary_gdn5_qkvz,
                            dictionary_mlp6_target_rank,
                        )

                        if dictionary_mlp6_target_rank() == 0:
                            output_parallel = apply_dictionary_gdn5_qkvz(
                                input_parallel, self.weight, output_parallel, layer=38, kind="out")
""".rstrip())
        path = "target/qwen4-model.py"
        source = (new / path).read_text()
        anchor = "if self.layer_idx in (34, 35, 36, 37, 38):"
        if source.count(anchor) != 4:
            raise ValueError("Block 39 frontier anchors changed")
        edit(path, source, source.replace(anchor, "if self.layer_idx in (34, 35, 36, 37, 38, 39):"))
    elif layer == 38:
        edit("gate/radiance_grouped_observer.py", '(37, "qkvz")):', '(37, "qkvz"), (38, "qkvz")):')
        anchor = """                        projected_states_qkvz = replay_prepared_gdn38(
                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                        )"""
        edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """

                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                        projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=38)
""".rstrip())
    elif layer == 37:
        edit("gate/radiance_grouped_observer.py", '(35, "qkv")):', '(35, "qkv"), (37, "qkvz")):')
        anchor = """                        projected_states_qkvz = replay_prepared_gdn37(
                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                        )"""
        edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """

                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                        projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=37)
""".rstrip())
    elif layer == 35:
        edit("gate/radiance_grouped_observer.py", '(33, "qkvz")):', '(33, "qkvz"), (35, "qkv")):')
        anchor = '                    qkv = replay_prepared_qsa35(hidden_states, self.qkv_proj.weight, qkv)'
        edit("target/qsa.py", anchor, anchor + """

                    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                    qkv = apply_dictionary_gdn5_qkvz(
                        hidden_states, self.qkv_proj.weight, qkv, layer=35, kind="qkv")
""".rstrip())
    elif kind == "out" and layer == 30:
        edit("gate/radiance_grouped_observer.py", '(30, "qkvz")):', '(30, "qkvz"), (30, "out")):')
        edit("gate/radiance_grouped_observer.py",
             '"layer30.", "gdn30."))):',
             '"layer30.", "gdn30.", "layer31.", "qsa31.", "ple31.", "frontier31."))):')
        anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn30")'
        edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                output_parallel = apply_dictionary_gdn5_qkvz(
                    input_parallel, self.weight, output_parallel, layer=30, kind="out")
""".rstrip())
        edit("target/hyperconnection.py", "26, 27, 28, 31, 37) for branch",
             "26, 27, 28, 30, 31, 37) for branch")
        anchor = '            observe_target_layer("layer28.mlp_result", mlp_out)'
        edit("target/qwen4-model.py", anchor, anchor + """
        if self.layer_idx == 30:
            observe_target_layer("layer30.mlp_result", mlp_out)
""".rstrip())
    elif kind == "out" and layer == 27:
        edit("gate/radiance_grouped_observer.py", '(27, "qkv")):', '(27, "qkv"), (27, "out")):')
        edit("gate/radiance_grouped_observer.py",
             '"layer27.", "qsa27.", "ple27."))):',
             '"layer27.", "qsa27.", "ple27.", "layer28.", "gdn28.", "layer29.", "gdn29."))):')
        anchor = '                output_parallel = replay_qsa27_output_reference(input_parallel, output_parallel)'
        edit("target/linear.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                output_parallel = apply_dictionary_gdn5_qkvz(
                    input_parallel, self.weight, output_parallel, layer=27, kind="out")
""" + anchor)
    elif kind == "out" and layer == 26:
        edit("gate/radiance_grouped_observer.py", '(26, "qkvz")):', '(26, "qkvz"), (26, "out")):')
        edit("gate/radiance_grouped_observer.py",
             '"layer26.", "gdn26."))):',
             '"layer26.", "gdn26.", "layer27.", "qsa27.", "ple27."))):')
        anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn26")'
        edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                output_parallel = apply_dictionary_gdn5_qkvz(
                    input_parallel, self.weight, output_parallel, layer=26, kind="out")
""".rstrip())
    elif kind == "out":
        edit("gate/radiance_grouped_observer.py", '(23, "qkv")):', '(23, "qkv"), (23, "out")):')
        anchor = '                output_parallel = replay_qsa23_output_reference(input_parallel, output_parallel)'
        edit("target/linear.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                output_parallel = apply_dictionary_gdn5_qkvz(
                    input_parallel, self.weight, output_parallel, layer=23, kind="out")
""" + anchor)
    elif layer == 27:
        edit("gate/radiance_grouped_observer.py", '(26, "out")):', '(26, "out"), (27, "qkv")):')
        anchor = '        observe_qsa("effective-qkv", qkv)'
        edit("target/qsa.py", anchor, """        if ".layers.27." in self.layer_name and self.qkv_proj.bias is None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

            qkv = apply_dictionary_gdn5_qkvz(
                hidden_states, self.qkv_proj.weight, qkv, layer=27, kind="qkv")
""" + anchor)
    elif layer == 33:
        edit("gate/radiance_grouped_observer.py", '(32, "qkvz")):', '(32, "qkvz"), (33, "qkvz")):')
        anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn33'
        edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                        projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=33)
""" + anchor)
    elif layer == 32:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(30, "out"), (30, "gate-up")):',
             '(30, "out"), (30, "gate-up"), (32, "qkvz")):')
        edit(path, 'for layer in range(28)\n      for kind in ("residual", "block", "injection")',
             'for layer in range(32)\n      for kind in ("residual", "block", "injection")')
        edit("target/qwen4-model.py", "            if layer_idx < 28:",
             "            if layer_idx < 32:")
        anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn32'
        edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                        projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=32)
""" + anchor)
    elif layer == 30:
        edit("gate/radiance_grouped_observer.py", '(29, "qkvz")):', '(29, "qkvz"), (30, "qkvz")):')
        anchor = '                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn30'
        edit("target/qwen_gdn_linear_attn.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=30)
""" + anchor)
    elif layer == 29:
        edit("gate/radiance_grouped_observer.py", '(28, "qkvz")):', '(28, "qkvz"), (29, "qkvz")):')
        anchor = '                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn29'
        edit("target/qwen_gdn_linear_attn.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=29)
""" + anchor)
    elif layer == 28:
        edit("gate/radiance_grouped_observer.py", '(27, "out")):', '(27, "out"), (28, "qkvz")):')
        anchor = '            projected_states_qkvz = replay_projection_family(\n                self.prefix, "qkvz", hidden_states, projected_states_qkvz'
        edit("target/qwen_gdn_linear_attn.py", anchor, """            if self.prefix.endswith(".layers.28.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=28)
""" + anchor)
    elif layer == 26:
        edit("gate/radiance_grouped_observer.py", '(26, "hc-down")):', '(26, "hc-down"), (26, "qkvz")):')
        anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(26, hidden_states, projected_states_qkvz)'
        edit("target/qwen_gdn_linear_attn.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=26)
""" + anchor)
    elif layer == 23:
        edit("gate/radiance_grouped_observer.py", '(22, "qkvz")):', '(22, "qkvz"), (23, "qkv")):')
        anchor = '            qkv = replay_qsa23_qk_reference(hidden_states, qkv)'
        edit("target/qsa.py", anchor, """            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

            qkv = apply_dictionary_gdn5_qkvz(
                hidden_states, self.qkv_proj.weight, qkv, layer=23, kind="qkv")
""" + anchor)
    else:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(21, "qkvz")):', '(21, "qkvz"), (22, "qkvz")):')
        for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
            source = (new / path).read_text()
            anchor = ', ".layers.20.linear_attn", ".layers.21.linear_attn")'
            if source.count(anchor) != count:
                raise ValueError(f"unexpected Block 22 lineage anchors in {path}")
            edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.22.linear_attn")'))
        path = "target/qwen_gdn_linear_attn.py"
        anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(22, hidden_states, projected_states_qkvz)'
        edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=22)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-twenty-two-writer":
    prefix = "writer-gdn22-rank1"
    plan = Path(sys.argv[4])
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 6144 * 2 or cell["rank"] != 1
            or cell["family"] != "writer-gdn22" or cell["positions"] != [44]
            or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 22 writer plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block22-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'family in ("writer-gdn17-out", "writer-qsa19", "writer-gdn20") and rank != 1',
         'family in ("writer-gdn17-out", "writer-qsa19", "writer-gdn20", "writer-gdn22") and rank != 1')
    edit(path, '"writer-gdn21": (6144, "qkvz")}[family]',
         '"writer-gdn21": (6144, "qkvz"), "writer-gdn22": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '                projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=22)'
    edit(path, marker, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn22")
""" + marker)
elif sys.argv[3:] == ["--dictionary-block-twenty-three-frontier"]:
    edit("gate/radiance_grouped_observer.py",
         '"layer22.", "gdn22."))):',
         '"layer22.", "gdn22.", "layer23.", "qsa23."))):')
elif sys.argv[3:] == ["--dictionary-block-twenty-three-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN22_STREAMED = {}',
         '_DICTIONARY_GDN22_STREAMED = {}\n_DICTIONARY_QSA23_STREAMED = {}\n_DICTIONARY_QSA23_WRITERS = set()')
    edit(path, '"writer-gdn20-out", "writer-gdn22")\n    if writer:',
         '"writer-gdn20-out", "writer-gdn22", "writer-qsa23")\n    if writer:')
    edit(path, '        registry, limit = _DICTIONARY_QSA19_READER_STREAMED, 8',
         '        registry, limit = _DICTIONARY_QSA19_READER_STREAMED, 8\n'
         '    if family == "qsa23":\n        registry, limit = _DICTIONARY_QSA23_STREAMED, 8')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN22_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN22_WRITERS, 4\n'
         '        if family == "writer-qsa23":\n'
         '            writer_frames, writer_limit = _DICTIONARY_QSA23_WRITERS, 4')
    anchor = '            capture_qsa_operands(23, hidden_states, self.qkv_proj.weight, qkv, kind="qkv")'
    edit("target/qsa.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            for family in ("qsa23", "writer-qsa23"):
                capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family=family)
""".rstrip())
    anchor = '                capture_qsa_operands(23, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa23")
""".rstrip())
elif sys.argv[3:] == ["--dictionary-block-twenty-six-frontier"]:
    edit("gate/radiance_grouped_observer.py",
         '"layer23.", "qsa23."))):',
         '"layer23.", "qsa23.", "layer26.", "gdn26."))):')
elif sys.argv[3:] == ["--dictionary-block-twenty-six-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN22_STREAMED = {}',
         '_DICTIONARY_GDN22_STREAMED = {}\n_DICTIONARY_GDN26_STREAMED = {}\n'
         '_DICTIONARY_GDN26_WRITERS = set()\n_DICTIONARY_HC26_STREAMED = {}')
    edit(path, '"writer-gdn20-out", "writer-gdn22", "writer-qsa23")\n    if writer:',
         '"writer-gdn20-out", "writer-gdn22", "writer-qsa23", "writer-gdn26")\n    if writer:')
    edit(path, '"gdn22", "writer-gdn22"):\n        shapes',
         '"gdn22", "writer-gdn22", "gdn26", "writer-gdn26"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN22_STREAMED, 4',
         '        registry, limit = _DICTIONARY_GDN22_STREAMED, 4\n'
         '    if family == "gdn26":\n        registry, limit = _DICTIONARY_GDN26_STREAMED, 8\n'
         '    if family == "hc26":\n        registry, limit = _DICTIONARY_HC26_STREAMED, 4')
    edit(path, '"gdn21", "gdn22") else 56 * 1024',
         '"gdn21", "gdn22", "gdn26") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN22_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN22_WRITERS, 4\n'
         '        if family == "writer-gdn26":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN26_WRITERS, 4')
    source = (new / path).read_text()
    anchor = 'if family in ("hc8", "hc12"):'
    if source.count(anchor) != 2:
        raise ValueError("unexpected HyperConnection capture bounds")
    edit(path, source, source.replace(anchor, 'if family in ("hc8", "hc12", "hc26"):'))
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.21.linear_attn", ".layers.22.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 26 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.26.linear_attn")'))
    anchor = '                capture_gdn_operands(26, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                for family in ("gdn26", "writer-gdn26"):
                    capture_dictionary_mlp6(
                        "qkvz", hidden_states, self.in_proj_qkvz.weight,
                        projected_states_qkvz, family=family)
""".rstrip())
    anchor = '                capture_gdn_operands(26, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn26")
""".rstrip())
    anchor = '            if hc22_site == "layer27.attn_hc_":'
    edit("target/hyperconnection.py", anchor, """            if hc22_site == "layer26.attn_hc_":
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("layer26.attn_hc_down_packed", down_and_injection)
                capture_dictionary_mlp6(
                    "down", xn, self.input_mix_weight_down_block_inject.weight,
                    down_and_injection, family="hc26")
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-twenty-six-writer":
    plan = Path(sys.argv[4])
    prefix = "writer-gdn26-rank0"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 6144 * 2 or cell["rank"] != 0
            or cell["family"] != "writer-gdn26" or cell["positions"] != [44]
            or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 26 writer plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block26-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'family in ("writer-gdn9-out", "writer-mlp9", "writer-gdn13-out", "writer-gdn14") and rank != 0',
         'family in ("writer-gdn9-out", "writer-mlp9", "writer-gdn13-out", "writer-gdn14", "writer-gdn26") and rank != 0')
    edit(path, '"writer-gdn22": (6144, "qkvz")}[family]',
         '"writer-gdn22": (6144, "qkvz"), "writer-gdn26": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '                projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=26)'
    edit(path, marker, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn26")
""" + marker)
elif sys.argv[3:] == ["--dictionary-block-twenty-seven-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_QSA23_STREAMED = {}',
         '_DICTIONARY_QSA23_STREAMED = {}\n_DICTIONARY_QSA27_STREAMED = {}\n_DICTIONARY_QSA27_WRITERS = set()')
    edit(path, '"writer-qsa23", "writer-gdn26")\n    if writer:',
         '"writer-qsa23", "writer-gdn26", "writer-qsa27")\n    if writer:')
    edit(path, '        registry, limit = _DICTIONARY_QSA23_STREAMED, 8',
         '        registry, limit = _DICTIONARY_QSA23_STREAMED, 8\n'
         '    if family == "qsa27":\n        registry, limit = _DICTIONARY_QSA27_STREAMED, 8')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_QSA23_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_QSA23_WRITERS, 4\n'
         '        if family == "writer-qsa27":\n'
         '            writer_frames, writer_limit = _DICTIONARY_QSA27_WRITERS, 4')
    anchor = '        observe_qsa("raw-qkv", qkv)'
    edit("target/qsa.py", anchor, anchor + """
        if ".layers.27." in self.layer_name and self.qkv_proj.bias is None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            for family in ("qsa27", "writer-qsa27"):
                capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family=family)
""".rstrip())
    anchor = '                output_parallel = replay_qsa27_output_reference(input_parallel, output_parallel)'
    edit("target/linear.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa27")
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-twenty-eight-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN26_STREAMED = {}',
         '_DICTIONARY_GDN26_STREAMED = {}\n_DICTIONARY_GDN28_STREAMED = {}\n_DICTIONARY_GDN28_WRITERS = set()')
    edit(path, '"writer-gdn26", "writer-qsa27")\n    if writer:',
         '"writer-gdn26", "writer-qsa27", "writer-gdn28")\n    if writer:')
    edit(path, '"gdn26", "writer-gdn26"):\n        shapes',
         '"gdn26", "writer-gdn26", "gdn28", "writer-gdn28"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN26_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN26_STREAMED, 8\n'
         '    if family == "gdn28":\n        registry, limit = _DICTIONARY_GDN28_STREAMED, 8')
    edit(path, '"gdn22", "gdn26") else 56 * 1024',
         '"gdn22", "gdn26", "gdn28") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN26_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN26_WRITERS, 4\n'
         '        if family == "writer-gdn28":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN28_WRITERS, 4')
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.22.linear_attn", ".layers.26.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 28 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.28.linear_attn")'))
    anchor = '                capture_gdn_operands(28, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                for family in ("gdn28", "writer-gdn28"):
                    capture_dictionary_mlp6(
                        "qkvz", hidden_states, self.in_proj_qkvz.weight,
                        projected_states_qkvz, family=family)
""".rstrip())
    anchor = '                capture_gdn_operands(28, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn28")
""".rstrip())
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-twenty-eight-writer":
    plan = Path(sys.argv[4])
    prefix = "writer-gdn28-rank1"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 6144 * 2 or cell["rank"] != 1
            or cell["family"] != "writer-gdn28" or cell["positions"] != [45]
            or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 28 writer plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block28-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'family in ("writer-gdn17-out", "writer-qsa19", "writer-gdn20", "writer-gdn22") and rank != 1',
         'family in ("writer-gdn17-out", "writer-qsa19", "writer-gdn20", "writer-gdn22", "writer-gdn28") and rank != 1')
    edit(path, '"writer-gdn26": (6144, "qkvz")}[family]',
         '"writer-gdn26": (6144, "qkvz"), "writer-gdn28": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '                projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=28)'
    edit(path, marker, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn28")
""" + marker)
elif sys.argv[3:] == ["--dictionary-block-twenty-eight-writer-lineage"]:
    anchor = '_WRITER_FRONTIER_SITES = {'
    edit("gate/radiance_grouped_observer.py", anchor, anchor + """
    *(f"writer.exit.{layer:02d}.{kind}" for layer in range(28)
      for kind in ("residual", "block", "injection")),
""".rstrip())
    edit("target/qwen4-model.py", "            if layer_idx < 22:",
         "            if layer_idx < 28:")
elif sys.argv[3:] == ["--dictionary-block-twenty-seven-writer-frontier"]:
    anchor = '_WRITER_FRONTIER_SITES = {'
    edit("gate/radiance_grouped_observer.py", anchor, anchor + """
    *(f"qsa27.{kind}" for kind in ("input", "raw-qkv", "effective-qkv", "main-query",
                                    "attention-result", "projection-input", "out_local", "out_reduced")),
    *(f"layer27.{kind}" for kind in ("input", "attention_input", "attention_result", "mlp_input", "mlp_result")),
    *(f"layer27.{branch}_hc_{kind}" for branch in ("attn", "mlp")
      for kind in ("residual_in", "block_in", "injection_in", "residual_out", "norm", "down", "up")),
""".rstrip())
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"writer-gdn26", "writer-qsa27", "writer-gdn28")\n    if writer:',
         '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out")\n    if writer:')
    edit(path, '        if family == "writer-qsa27":\n            writer_frames, writer_limit = _DICTIONARY_QSA27_WRITERS, 4',
         '        if family in ("writer-qsa27", "writer-qsa27-out"):\n'
         '            writer_frames, writer_limit = _DICTIONARY_QSA27_WRITERS, 8')
    anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa27")'
    edit("target/linear.py", anchor, anchor + '\n'
         '                capture_dictionary_mlp6(\n'
         '                    "out", input_parallel, self.weight, output_parallel, family="writer-qsa27-out")')
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-twenty-seven-writer":
    plan = Path(sys.argv[4])
    names = []
    for rank, position in ((0, 45), (1, 44)):
        prefix = f"writer-qsa27-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != 4608 * 2 or cell["rank"] != rank
                or cell["family"] != "writer-qsa27" or cell["positions"] != [position]
                or cell["width"] != 4608 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 27 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"writer-gdn28-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"writer-gdn28": (6144, "qkvz")}[family]',
         '"writer-gdn28": (6144, "qkvz"), "writer-qsa27": (4608, "qkv")}[family]')
    anchor = '    else:\n        operand_changes = [key for key in arm if key != "step" and arm[key] != expected[key]]'
    edit(path, anchor, """    elif family == "writer-gdn28" and positions == [45]:
        # This replay deliberately changes writer position 44 upstream.
        # Keep all packet gates and authenticate position 45 before replacing it.
        operand_changes = [key for key in ("slot", "rows") if arm[key] != expected[key]]
        operand_changes.extend(key for key in ("input_sha256", "stock_sha256")
                               if arm[key][1] != expected[key][1])
""" + anchor)
    anchor = '            qkv = apply_dictionary_gdn5_qkvz(\n                hidden_states, self.qkv_proj.weight, qkv, layer=27, kind="qkv")'
    edit("target/qsa.py", anchor, """            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

            qkv = apply_dictionary_writer_gdn5(hidden_states, qkv, family="writer-qsa27")
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-twenty-eight-rebased-writer":
    plan = Path(sys.argv[4])
    prefix = "writer-gdn28-rank1"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 2 * 6144 * 2 or cell["rank"] != 1
            or cell["family"] != "writer-gdn28" or cell["positions"] != [44, 45]
            or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Rebased Block 28 writer plan failed scope or payload validation")
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        if target not in records:
            raise ValueError("Rebased Block 28 plan must replace the previously sealed writer")
        target.write_bytes(data)
elif sys.argv[3:] == ["--dictionary-block-twenty-nine-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN28_STREAMED = {}',
         '_DICTIONARY_GDN28_STREAMED = {}\n_DICTIONARY_GDN29_STREAMED = {}\n_DICTIONARY_GDN29_WRITERS = set()')
    edit(path, '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out")\n    if writer:',
         '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out", "writer-gdn29")\n    if writer:')
    edit(path, '"gdn28", "writer-gdn28"):\n        shapes',
         '"gdn28", "writer-gdn28", "gdn29", "writer-gdn29"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN28_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN28_STREAMED, 8\n'
         '    if family == "gdn29":\n        registry, limit = _DICTIONARY_GDN29_STREAMED, 8')
    edit(path, '"gdn26", "gdn28") else 56 * 1024',
         '"gdn26", "gdn28", "gdn29") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN28_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN28_WRITERS, 4\n'
         '        if family == "writer-gdn29":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN29_WRITERS, 4')
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.26.linear_attn", ".layers.28.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 28 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.29.linear_attn")'))
    edit("gate/radiance_grouped_observer.py", "def captures_layer29_boundary():\n    return _RESIDENT_LAYER29",
         """def captures_layer29_boundary():
    directory = _observer_directory()
    return _RESIDENT_LAYER29 or bool(
        directory and (Path(directory) / "target-heldout-event").is_file()
        and _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None
    )""")
    anchor = '                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn29'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                for family in ("gdn29", "writer-gdn29"):
                    capture_dictionary_mlp6(
                        "qkvz", hidden_states, self.in_proj_qkvz.weight,
                        projected_states_qkvz, family=family)
""" + anchor)
    anchor = '            observe_target_layer("gdn29.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            if bias_ is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn29")
""".rstrip())
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-twenty-nine-writer":
    plan = Path(sys.argv[4])
    names = []
    for rank, positions in ((0, [45]), (1, [44, 45])):
        prefix = f"writer-gdn29-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * 6144 * 2 or cell["rank"] != rank
                or cell["family"] != "writer-gdn29" or cell["positions"] != positions
                or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 29 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"block29-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"writer-qsa27": (4608, "qkv")}[family]',
         '"writer-qsa27": (4608, "qkv"), "writer-gdn29": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '                projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=29)'
    edit(path, marker, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn29")
""" + marker)
elif sys.argv[3:] == ["--dictionary-block-thirty-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN29_STREAMED = {}',
         '_DICTIONARY_GDN29_STREAMED = {}\n_DICTIONARY_GDN30_STREAMED = {}\n_DICTIONARY_GDN30_WRITERS = set()')
    edit(path, '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out", "writer-gdn29")\n    if writer:',
         '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out", "writer-gdn29", "writer-gdn30")\n    if writer:')
    edit(path, '"gdn29", "writer-gdn29"):\n        shapes',
         '"gdn29", "writer-gdn29", "gdn30", "writer-gdn30"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN29_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN29_STREAMED, 8\n'
         '    if family == "gdn30":\n        registry, limit = _DICTIONARY_GDN30_STREAMED, 8')
    edit(path, '"gdn28", "gdn29") else 56 * 1024',
         '"gdn28", "gdn29", "gdn30") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN29_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN29_WRITERS, 4\n'
         '        if family == "writer-gdn30":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN30_WRITERS, 4')
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.28.linear_attn", ".layers.29.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 28 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.30.linear_attn")'))

    path = "gate/radiance_grouped_observer.py"
    edit(path, '"layer29.", "gdn29."))):', '"layer29.", "gdn29.", "layer30.", "gdn30."))):')
    edit(path, '    return _RESIDENT_EXIT30 and (Path(directory) / "target-resident-layer30-boundary").is_file()',
         """    return bool(directory and (
        (_RESIDENT_EXIT30 and (Path(directory) / "target-resident-layer30-boundary").is_file())
        or ((Path(directory) / "target-heldout-event").is_file()
            and _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None)
    ))""")
    anchor = '                capture_gdn_operands(30, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                for family in ("gdn30", "writer-gdn30"):
                    capture_dictionary_mlp6(
                        "qkvz", hidden_states, self.in_proj_qkvz.weight,
                        projected_states_qkvz, family=family)
""".rstrip())
    anchor = '            observe_target_layer("gdn30.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            if self.bias is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn30")
""".rstrip())
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-writer":
    plan = Path(sys.argv[4])
    names = []
    for rank, positions in ((0, [44, 45]), (1, [44])):
        prefix = f"writer-gdn30-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * 6144 * 2 or cell["rank"] != rank
                or cell["family"] != "writer-gdn30" or cell["positions"] != positions
                or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 30 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"block30-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"writer-gdn29": (6144, "qkvz")}[family]',
         '"writer-gdn29": (6144, "qkvz"), "writer-gdn30": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '                projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=30)'
    edit(path, marker, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn30")
""" + marker)
elif sys.argv[3:] == ["--dictionary-block-thirty-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN30_STREAMED = {}',
         '_DICTIONARY_GDN30_STREAMED = {}\n_DICTIONARY_GDN30_STREAMED = {}\n_DICTIONARY_GDN30_WRITERS = set()')
    edit(path, '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out", "writer-gdn30")\n    if writer:',
         '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out", "writer-gdn30", "writer-gdn30")\n    if writer:')
    edit(path, '"gdn30", "writer-gdn30"):\n        shapes',
         '"gdn30", "writer-gdn30", "gdn30", "writer-gdn30"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN30_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN30_STREAMED, 8\n'
         '    if family == "gdn30":\n        registry, limit = _DICTIONARY_GDN30_STREAMED, 8')
    edit(path, '"gdn28", "gdn30") else 56 * 1024',
         '"gdn28", "gdn30", "gdn30") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN30_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN30_WRITERS, 4\n'
         '        if family == "writer-gdn30":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN30_WRITERS, 4')
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.28.linear_attn", ".layers.30.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 28 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.30.linear_attn")'))

    path = "gate/radiance_grouped_observer.py"
    edit(path, '"layer30.", "gdn30."))):', '"layer30.", "gdn30.", "layer30.", "gdn30."))):')
    edit(path, '    return _RESIDENT_EXIT30 and (Path(directory) / "target-resident-layer30-boundary").is_file()',
         """    return bool(directory and (
        (_RESIDENT_EXIT30 and (Path(directory) / "target-resident-layer30-boundary").is_file())
        or ((Path(directory) / "target-heldout-event").is_file()
            and _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None)
    ))""")
    anchor = '                capture_gdn_operands(30, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                for family in ("gdn30", "writer-gdn30"):
                    capture_dictionary_mlp6(
                        "qkvz", hidden_states, self.in_proj_qkvz.weight,
                        projected_states_qkvz, family=family)
""".rstrip())
    anchor = '            observe_target_layer("gdn30.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            if self.bias is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn30")
""".rstrip())
elif sys.argv[3:] == ["--dictionary-block-thirty-mlp"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"layer30.", "gdn30.", "layer31.",',
         '"layer30.", "gdn30.", "mlp30.", "layer31.",')
    edit(path, "_DICTIONARY_GDN30_STREAMED = {}", "_DICTIONARY_GDN30_STREAMED = {}\n_DICTIONARY_MLP30_STREAMED = {}")
    edit(path, 'shapes = _DICTIONARY_MLP_PROJECTIONS if family == "mlp6" else',
         'shapes = _DICTIONARY_MLP_PROJECTIONS if family in ("mlp6", "mlp30") else')
    edit(path, '        registry, limit = _DICTIONARY_GDN30_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN30_STREAMED, 8\n'
         '    if family == "mlp30":\n        registry, limit = _DICTIONARY_MLP30_STREAMED, 12')
    path = "target/qwen4-model.py"
    source = (new / path).read_text()
    first = '        if prefix.endswith(".layers.13.mlp"):'
    end = '        if prefix.endswith(".layers.9.mlp"):'
    template = source[source.index(first):source.index(end)]
    hook = template.replace(".layers.13.mlp", ".layers.30.mlp").replace("mlp13.", "mlp30.")
    hook = hook.replace("import observe_target_layer",
                        "import capture_dictionary_mlp6, observe_target_layer")
    hook = hook.replace("def capture(_module, args, output):", "def capture(module, args, output):")
    hook = hook.replace('                        observe_target_layer(f"mlp30.{site}.input", args[0])',
                        '                        observe_target_layer(f"mlp30.{site}.input", args[0])\n'
                        '                        capture_dictionary_mlp6(site, args[0], module.weight, tensor, family="mlp30")')
    edit(path, end, hook + end)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-shared":
    plan = Path(sys.argv[4])
    prefix = "block30-gate-up-rank1"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 4 * 512 * 2
            or (cell["rank"], cell["positions"], cell["changed_positions"]) != (1, [46, 47, 48, 49], [48])
            or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 30 shared gate-up plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block30-out-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(30, "out")):', '(30, "out"), (30, "gate-up")):')
    anchor = '    if kind == "gate-up" and digest(result[start:start + 3]) != digest(stock[start:start + 3]):'
    edit(path, anchor, """    if layer == 30 and kind == "gate-up" and (
            rank != 1 or cell.get("changed_positions") != [48]
            or digest(result[start:start + 2]) != digest(stock[start:start + 2])
            or digest(result[start + 3:stop]) != digest(stock[start + 3:stop])):
        raise ValueError("Block 30 shared gate-up correction escaped its rank or position")
    if layer != 30 and kind == "gate-up" and digest(result[start:start + 3]) != digest(stock[start:start + 3]):""")
    anchor = '                    observe_target_layer(target, tensor)\n                return capture\n\n            self.gate.register_forward_hook(reader_mlp_tap("router"))'
    path = "target/qwen4-model.py"
    source = (new / path).read_text()
    start = source.index('        if prefix.endswith(".layers.30.mlp"):')
    end = source.index('        if prefix.endswith(".layers.9.mlp"):', start)
    section = source[start:end]
    if section.count(anchor) != 1:
        raise ValueError("Block 30 shared projection hook changed")
    edit(path, section, section.replace(anchor, """                    observe_target_layer(target, tensor)
                    if site == "gate-up":
                        from vllm.v1.worker.gpu.radiance_grouped_observer import (
                            apply_dictionary_gdn5_qkvz, dictionary_mlp6_target_rank,
                        )

                        if dictionary_mlp6_target_rank() == 1:
                            effective = apply_dictionary_gdn5_qkvz(
                                args[0], module.weight, tensor, layer=30, kind="gate-up")
                            observe_target_layer("mlp30.gate-up.effective", effective)
                            if effective is not tensor:
                                return (effective, *output[1:]) if isinstance(output, tuple) else effective
                return capture

            self.gate.register_forward_hook(reader_mlp_tap("router"))"""))
elif sys.argv[3:] == ["--dictionary-block-thirty-two-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN30_STREAMED = {}',
         '_DICTIONARY_GDN30_STREAMED = {}\n_DICTIONARY_GDN32_STREAMED = {}\n_DICTIONARY_GDN32_WRITERS = set()')
    edit(path, '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out", "writer-gdn29", "writer-gdn30")\n    if writer:',
         '"writer-gdn26", "writer-qsa27", "writer-gdn28", "writer-qsa27-out", "writer-gdn29", "writer-gdn30", "writer-gdn32")\n    if writer:')
    edit(path, '"gdn30", "writer-gdn30"):\n        shapes',
         '"gdn30", "writer-gdn30", "gdn32", "writer-gdn32"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN30_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN30_STREAMED, 8\n'
         '    if family == "gdn32":\n        registry, limit = _DICTIONARY_GDN32_STREAMED, 8')
    edit(path, '"gdn29", "gdn30") else 56 * 1024',
         '"gdn29", "gdn30", "gdn32") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN30_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN30_WRITERS, 4\n'
         '        if family == "writer-gdn32":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN32_WRITERS, 4')
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.29.linear_attn", ".layers.30.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 28 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.32.linear_attn")'))


    edit("gate/radiance_grouped_observer.py",
         '"qsa31.", "ple31.", "frontier31."))):',
         '"qsa31.", "ple31.", "frontier31.", "frontier32.", "gdn32."))):')
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn32'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        for family in ("gdn32", "writer-gdn32"):
                            capture_dictionary_mlp6(
                                "qkvz", hidden_states, self.in_proj_qkvz.weight,
                                projected_states_qkvz, family=family)
""" + anchor)
    anchor = '                    capture_gdn_operands(tail_layer, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                    if tail_layer == 32:
                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn32")
""".rstrip())
elif sys.argv[3:] == ["--dictionary-block-thirty-one-writer-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '_WRITER_FRONTIER_SITES = {'
    edit(path, anchor, anchor + """
    *(f"qsa31.{kind}" for kind in ("input", "raw-qkv", "effective-qkv", "attention-result",
                                    "projection-input", "projection-output", "out_local")),
    *(f"ple31.{kind}" for kind in ("embedding", "packed_kv", "gated", "conv_input")),
    *(f"layer31.{branch}_hc_{kind}" for branch in ("attn", "mlp")
      for kind in ("residual_in", "block_in", "injection_in", "residual_out", "norm", "down", "up")),
""".rstrip())
    edit(path, '_DICTIONARY_QSA27_WRITERS = set()', '_DICTIONARY_QSA27_WRITERS = set()\n_DICTIONARY_QSA31_WRITERS = set()')
    edit(path, '"writer-gdn30", "writer-gdn32")\n    if writer:',
         '"writer-gdn30", "writer-gdn32", "writer-qsa31", "writer-qsa31-out")\n    if writer:')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_QSA27_WRITERS, 8',
         '            writer_frames, writer_limit = _DICTIONARY_QSA27_WRITERS, 8\n'
         '        if family in ("writer-qsa31", "writer-qsa31-out"):\n'
         '            writer_frames, writer_limit = _DICTIONARY_QSA31_WRITERS, 8')
    path = "target/qsa.py"
    edit(path, '                "raw-qkv", "attention-result", "projection-input",\n            ):',
         '                "input", "raw-qkv", "effective-qkv", "attention-result", "projection-input", "projection-output",\n            ):')
    anchor = '        observe_qsa("raw-qkv", qkv)'
    edit(path, anchor, anchor + """
        if ".layers.31." in self.layer_name and self.qkv_proj.bias is None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa31")
""".rstrip())
    anchor = '            observe_target_layer("qsa31.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            if bias_ is None and self.bias is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6(
                    "out", input_parallel, self.weight, output_parallel, family="writer-qsa31-out")
""".rstrip())
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-one-writer":
    plan = Path(sys.argv[4])
    names = []
    for family, rank, positions, width in (
            ("writer-qsa31", 0, [44, 45], 4608), ("writer-qsa31-out", 1, [45], 2048)):
        prefix = f"{family}-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * width * 2 or cell["rank"] != rank
                or cell["family"] != family or cell["positions"] != positions
                or cell["width"] != width or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 31 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"block32-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"writer-gdn30": (6144, "qkvz")}[family]',
         '"writer-gdn30": (6144, "qkvz"), "writer-qsa31": (4608, "qkv"), '
         '"writer-qsa31-out": (2048, "out")}[family]')
    anchor = '    if (family in ("writer-gdn17-out",'
    edit(path, anchor, '    if (family == "writer-qsa31" and rank != 0) or (family == "writer-qsa31-out" and rank != 1):\n'
         '        return stock\n' + anchor)
    anchor = '            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa31")'
    edit("target/qsa.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

            qkv = apply_dictionary_writer_gdn5(hidden_states, qkv, family="writer-qsa31")
""".rstrip())
    anchor = '                    "out", input_parallel, self.weight, output_parallel, family="writer-qsa31-out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-qsa31-out")
""".rstrip())
elif len(sys.argv) == 6 and sys.argv[3] == "--dictionary-block-thirty-two-rebased-writers":
    output_plan, writer_plan = map(Path, sys.argv[4:6])
    names = []
    for plan, family, rank, positions, width in (
            (output_plan, "writer-qsa31-out", 0, [44, 45], 2048),
            (writer_plan, "writer-gdn32", 0, [44, 45], 6144),
            (writer_plan, "writer-gdn32", 1, [44], 6144)):
        prefix = f"{family}-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * width * 2 or cell["rank"] != rank
                or cell["family"] != family or cell["positions"] != positions
                or cell["width"] != width or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 31/32 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"writer-qsa31-out-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(family == "writer-qsa31" and rank != 0) or (family == "writer-qsa31-out" and rank != 1)',
         'family == "writer-qsa31" and rank != 0')
    edit(path, '"writer-qsa31-out": (2048, "out")}[family]',
         '"writer-qsa31-out": (2048, "out"), "writer-gdn32": (6144, "qkvz")}[family]')
    anchor = '                        projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=32)'
    edit("target/qwen_gdn_linear_attn.py", marker, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                        projected_states_qkvz = apply_dictionary_writer_gdn5(
                            hidden_states, projected_states_qkvz, family="writer-gdn32")
""" + marker)
elif sys.argv[3:] == ["--dictionary-block-thirty-three-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN32_STREAMED = {}',
         '_DICTIONARY_GDN32_STREAMED = {}\n_DICTIONARY_GDN33_STREAMED = {}\n_DICTIONARY_GDN33_WRITERS = set()')
    edit(path, '"writer-gdn32", "writer-qsa31", "writer-qsa31-out")\n    if writer:',
         '"writer-gdn32", "writer-qsa31", "writer-qsa31-out", "writer-gdn33")\n    if writer:')
    edit(path, '"gdn32", "writer-gdn32"):\n        shapes',
         '"gdn32", "writer-gdn32", "gdn33", "writer-gdn33"):\n        shapes')
    edit(path, '        registry, limit = _DICTIONARY_GDN32_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN32_STREAMED, 8\n'
         '    if family == "gdn33":\n        registry, limit = _DICTIONARY_GDN33_STREAMED, 8')
    edit(path, '"gdn30", "gdn32") else 56 * 1024',
         '"gdn30", "gdn32", "gdn33") else 56 * 1024')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN32_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN32_WRITERS, 4\n'
         '        if family == "writer-gdn33":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN33_WRITERS, 4')
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.30.linear_attn", ".layers.32.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 33 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.33.linear_attn")'))


    edit("gate/radiance_grouped_observer.py",
         '"frontier32.", "gdn32."))):',
         '"frontier32.", "gdn32.", "layer33.", "gdn33."))):')
    edit("gate/radiance_grouped_observer.py",
         '    return bool(directory and (Path(directory) / "target-layer33-boundary").is_file())',
         """    return bool(directory and (
        (Path(directory) / "target-layer33-boundary").is_file()
        or ((Path(directory) / "target-heldout-event").is_file()
            and _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None)
    ))""")
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn33'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        for family in ("gdn33", "writer-gdn33"):
                            capture_dictionary_mlp6(
                                "qkvz", hidden_states, self.in_proj_qkvz.weight,
                                projected_states_qkvz, family=family)
""" + anchor)
    anchor = '                    capture_gdn_operands(tail_layer, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                    if tail_layer == 33:
                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn33")
""".rstrip())
elif sys.argv[3:] == ["--dictionary-block-thirty-one-writer-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '_WRITER_FRONTIER_SITES = {'
    edit(path, anchor, anchor + """
    *(f"qsa31.{kind}" for kind in ("input", "raw-qkv", "effective-qkv", "attention-result",
                                    "projection-input", "projection-output", "out_local")),
    *(f"ple31.{kind}" for kind in ("embedding", "packed_kv", "gated", "conv_input")),
    *(f"layer31.{branch}_hc_{kind}" for branch in ("attn", "mlp")
      for kind in ("residual_in", "block_in", "injection_in", "residual_out", "norm", "down", "up")),
""".rstrip())
    edit(path, '_DICTIONARY_QSA27_WRITERS = set()', '_DICTIONARY_QSA27_WRITERS = set()\n_DICTIONARY_QSA31_WRITERS = set()')
    edit(path, '"writer-gdn32", "writer-qsa31", "writer-qsa31-out")\n    if writer:',
         '"writer-gdn30", "writer-gdn33", "writer-qsa31", "writer-qsa31-out")\n    if writer:')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_QSA27_WRITERS, 8',
         '            writer_frames, writer_limit = _DICTIONARY_QSA27_WRITERS, 8\n'
         '        if family in ("writer-qsa31", "writer-qsa31-out"):\n'
         '            writer_frames, writer_limit = _DICTIONARY_QSA31_WRITERS, 8')
    path = "target/qsa.py"
    edit(path, '                "raw-qkv", "attention-result", "projection-input",\n            ):',
         '                "input", "raw-qkv", "effective-qkv", "attention-result", "projection-input", "projection-output",\n            ):')
    anchor = '        observe_qsa("raw-qkv", qkv)'
    edit(path, anchor, anchor + """
        if ".layers.31." in self.layer_name and self.qkv_proj.bias is None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa31")
""".rstrip())
    anchor = '            observe_target_layer("qsa31.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            if bias_ is None and self.bias is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6(
                    "out", input_parallel, self.weight, output_parallel, family="writer-qsa31-out")
""".rstrip())
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-one-writer":
    plan = Path(sys.argv[4])
    names = []
    for family, rank, positions, width in (
            ("writer-qsa31", 0, [44, 45], 4608), ("writer-qsa31-out", 1, [45], 2048)):
        prefix = f"{family}-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * width * 2 or cell["rank"] != rank
                or cell["family"] != family or cell["positions"] != positions
                or cell["width"] != width or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 31 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"block32-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"writer-gdn30": (6144, "qkvz")}[family]',
         '"writer-gdn30": (6144, "qkvz"), "writer-qsa31": (4608, "qkv"), '
         '"writer-qsa31-out": (2048, "out")}[family]')
    anchor = '    if (family in ("writer-gdn17-out",'
    edit(path, anchor, '    if (family == "writer-qsa31" and rank != 0) or (family == "writer-qsa31-out" and rank != 1):\n'
         '        return stock\n' + anchor)
    anchor = '            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa31")'
    edit("target/qsa.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

            qkv = apply_dictionary_writer_gdn5(hidden_states, qkv, family="writer-qsa31")
""".rstrip())
    anchor = '                    "out", input_parallel, self.weight, output_parallel, family="writer-qsa31-out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-qsa31-out")
""".rstrip())
elif len(sys.argv) == 6 and sys.argv[3] == "--dictionary-block-thirty-two-rebased-writers":
    output_plan, writer_plan = map(Path, sys.argv[4:6])
    names = []
    for plan, family, rank, positions, width in (
            (output_plan, "writer-qsa31-out", 0, [44, 45], 2048),
            (writer_plan, "writer-gdn33", 0, [44, 45], 6144),
            (writer_plan, "writer-gdn33", 1, [44], 6144)):
        prefix = f"{family}-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * width * 2 or cell["rank"] != rank
                or cell["family"] != family or cell["positions"] != positions
                or cell["width"] != width or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 31/32 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"writer-qsa31-out-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(family == "writer-qsa31" and rank != 0) or (family == "writer-qsa31-out" and rank != 1)',
         'family == "writer-qsa31" and rank != 0')
    edit(path, '"writer-qsa31-out": (2048, "out")}[family]',
         '"writer-qsa31-out": (2048, "out"), "writer-gdn33": (6144, "qkvz")}[family]')
    anchor = '                        projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=32)'
    edit("target/qwen_gdn_linear_attn.py", marker, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                        projected_states_qkvz = apply_dictionary_writer_gdn5(
                            hidden_states, projected_states_qkvz, family="writer-gdn33")
""" + marker)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-three-writer":
    plan = Path(sys.argv[4])
    names = []
    for rank, positions in ((0, [44, 45]), (1, [44, 45])):
        prefix = f"writer-gdn33-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * 6144 * 2 or cell["rank"] != rank
                or cell["family"] != "writer-gdn33" or cell["positions"] != positions
                or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 33 writer plan failed scope or payload validation")
        for suffix, data in (("manifest", manifest), ("raw", raw),
                             ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            target = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with target.open("xb") as stream:
                stream.write(data)
            target.chmod(0o600)
            records.append(target)
            names.append(target.name)
    anchor = '"block33-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"writer-gdn32": (6144, "qkvz")}[family]',
         '"writer-gdn32": (6144, "qkvz"), "writer-gdn33": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '                        projected_states_qkvz = apply_dictionary_gdn5_qkvz(\n'
    marker = anchor + '                            hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=33)'
    edit(path, marker, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                        projected_states_qkvz = apply_dictionary_writer_gdn5(
                            hidden_states, projected_states_qkvz, family="writer-gdn33")
""" + marker)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-nine-writer":
    plan = Path(sys.argv[4])
    prefix = "writer-qsa39-rank1"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 9216 or cell["rank"] != 1
            or cell["family"] != "writer-qsa39" or cell["positions"] != [44]
            or cell["width"] != 4608 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 39 writer plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block39-out-rank0.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(family in ("writer-gdn36", "writer-gdn37") and rank != 0):',
         '(family in ("writer-gdn36", "writer-gdn37") and rank != 0) or (family == "writer-qsa39" and rank != 1):')
    edit(path, '"writer-gdn37": (6144, "qkvz")}[family]',
         '"writer-gdn37": (6144, "qkvz"), "writer-qsa39": (4608, "qkv")}[family]')
    anchor = '                    from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_qsa39'
    edit("target/qsa.py", anchor, """                    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                    qkv = apply_dictionary_writer_gdn5(hidden_states, qkv, family="writer-qsa39")
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-seven-writer":
    plan = Path(sys.argv[4])
    prefix = "writer-gdn37-rank0"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 12288 or cell["rank"] != 0
            or cell["family"] != "writer-gdn37" or cell["positions"] != [45]
            or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 37 writer plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block37-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(family == "writer-gdn36" and rank != 0):',
         '(family in ("writer-gdn36", "writer-gdn37") and rank != 0):')
    edit(path, '"writer-gdn36": (6144, "qkvz")}[family]',
         '"writer-gdn36": (6144, "qkvz"), "writer-gdn37": (6144, "qkvz")}[family]')
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn37'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                        projected_states_qkvz = apply_dictionary_writer_gdn5(
                            hidden_states, projected_states_qkvz, family="writer-gdn37")
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-six-writer":
    plan = Path(sys.argv[4])
    prefix = "writer-gdn36-rank0"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 12288 or cell["rank"] != 0
            or cell["family"] != "writer-gdn36" or cell["positions"] != [45]
            or cell["width"] != 6144 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 36 writer plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block37-qkvz-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(family == "writer-gdn34-out" and rank != 1):',
         '(family == "writer-gdn34-out" and rank != 1) or (family == "writer-gdn36" and rank != 0):')
    edit(path, '"writer-gdn34-out": (2048, "out")}[family]',
         '"writer-gdn34-out": (2048, "out"), "writer-gdn36": (6144, "qkvz")}[family]')
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn36'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                        projected_states_qkvz = apply_dictionary_writer_gdn5(
                            hidden_states, projected_states_qkvz, family="writer-gdn36")
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-thirty-six-writer-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    "frontier36.attention_input", "gdn36.qkv", "gdn36.z",
""".rstrip())
    edit(path, '_DICTIONARY_GDN37_WRITERS = set()',
         '_DICTIONARY_GDN37_WRITERS = set()\n_DICTIONARY_GDN36_WRITERS = set()')
    edit(path, '"writer-gdn34-out", "writer-gdn37")\n    if writer:',
         '"writer-gdn34-out", "writer-gdn37", "writer-gdn36")\n    if writer:')
    edit(path, '"gdn37", "writer-gdn37"):\n        shapes',
         '"gdn37", "writer-gdn37", "writer-gdn36"):\n        shapes')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN37_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN37_WRITERS, 4\n'
         '        if family == "writer-gdn36":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN36_WRITERS, 4')
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn36'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6(
                            "qkvz", hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, family="writer-gdn36")
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-thirty-seven-writer-lineage"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'for layer in range(35)\n      for kind in ("residual", "block", "injection"))',
         'for layer in range(37)\n      for kind in ("residual", "block", "injection"))')
    edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    *(f"frontier{layer}.{kind}" for layer in (36, 37)
      for kind in ("residual", "block", "injection", "attention_input", "attention_return", "mlp_input")),
    *(f"gdn36.{kind}" for kind in ("qkv", "z", "conv", "recurrent", "normalized", "out_local", "out_reduced")),
    *(f"layer35.mlp_hc_{kind}" for kind in
      ("block_in", "injection_in", "residual_in", "norm", "down", "silu", "up", "residual_out")),
""".rstrip())
    anchor = '            if layer_idx < 35:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier'
    edit("target/qwen4-model.py", anchor, anchor.replace("layer_idx < 35", "layer_idx < 37"))
elif sys.argv[3:] == ["--dictionary-block-thirty-seven-writer-state"]:
    for path, count in (("gate/radiance_grouped_observer.py", 1), ("target/qwen_gdn_linear_attn.py", 4)):
        source = (new / path).read_text()
        anchor = ', ".layers.32.linear_attn", ".layers.33.linear_attn")'
        if source.count(anchor) != count:
            raise ValueError(f"unexpected Block 37 lineage anchors in {path}")
        edit(path, source, source.replace(anchor, anchor[:-1] + ', ".layers.37.linear_attn")'))
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    "frontier37.attention_input", "gdn37.qkv", "gdn37.z",
""".rstrip())
    edit(path, '_DICTIONARY_GDN37_STREAMED = {}',
         '_DICTIONARY_GDN37_STREAMED = {}\n_DICTIONARY_GDN37_WRITERS = set()')
    edit(path, '"writer-gdn34-out")\n    if writer:',
         '"writer-gdn34-out", "writer-gdn37")\n    if writer:')
    edit(path, '"writer-gdn34-out", "gdn37"):\n        shapes',
         '"writer-gdn34-out", "gdn37", "writer-gdn37"):\n        shapes')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_GDN34_WRITERS, 4',
         '            writer_frames, writer_limit = _DICTIONARY_GDN34_WRITERS, 4\n'
         '        if family == "writer-gdn37":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN37_WRITERS, 4')
    anchor = '                            "qkvz", hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, family="gdn37")'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                        capture_dictionary_mlp6(
                            "qkvz", hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, family="writer-gdn37")
""".rstrip())
elif sys.argv[3:] == ["--dictionary-block-thirty-nine-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_QSA35_READS = set()',
         '_DICTIONARY_QSA35_READS = set()\n_DICTIONARY_QSA39_READS = set()')
    edit(path, 'if number not in (7, 35):', 'if number not in (7, 35, 39):')
    edit(path, 'reads = _DICTIONARY_QSA7_READS if number == 7 else _DICTIONARY_QSA35_READS',
         'reads = {7: _DICTIONARY_QSA7_READS, 35: _DICTIONARY_QSA35_READS, 39: _DICTIONARY_QSA39_READS}[number]')
    anchor = '            raise ValueError("missing authenticated QSA35 cache reads")'
    edit(path, anchor, anchor + """
        if _DICTIONARY_QSA39_READS != set(_DICTIONARY_PLACEMENTS):
            raise ValueError("missing authenticated QSA39 cache reads")
""".rstrip())
    edit(path, '_DICTIONARY_QSA35_STREAMED = {}',
         '_DICTIONARY_QSA35_STREAMED = {}\n_DICTIONARY_QSA39_STREAMED = {}')
    edit(path, '        registry, limit = _DICTIONARY_QSA35_STREAMED, 8',
         '        registry, limit = _DICTIONARY_QSA35_STREAMED, 8\n'
         '    if family == "qsa39":\n        registry, limit = _DICTIONARY_QSA39_STREAMED, 8')
    anchor = '        if ".layers.35." in layer.layer_name:'
    edit("target/qsa.py", anchor, """        if ".layers.39." in layer.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa7_read

            capture_dictionary_qsa7_read(
                query[:num_tokens], key_cache, value_cache, logical_indices,
                attn_metadata.block_table, token_to_req, output[:num_tokens], number=39)
""" + anchor)
    anchor = '                    from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_qsa39'
    edit("target/qsa.py", anchor, """                    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                    capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="qsa39")
""" + anchor)
    anchor = '                    if tail_layer == 35:\n                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6'
    edit("target/linear.py", anchor, """                    if tail_layer == 39:
                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa39")
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-thirty-eight-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"frontier37.", "gdn37.", "layer37."))):',
         '"frontier37.", "gdn37.", "layer37.", "frontier38.", "gdn38.", "layer38."))):')
    edit(path, '_DICTIONARY_GDN37_STREAMED = {}',
         '_DICTIONARY_GDN37_STREAMED = {}\n_DICTIONARY_GDN38_STREAMED = {}')
    edit(path, '"gdn37", "writer-gdn37", "writer-gdn36"):\n        shapes',
         '"gdn37", "writer-gdn37", "writer-gdn36", "gdn38"):\n        shapes')
    edit(path, '"gdn33", "gdn37") else 56 * 1024',
         '"gdn33", "gdn37", "gdn38") else 56 * 1024')
    edit(path, '        registry, limit = _DICTIONARY_GDN37_STREAMED, 8',
         '        registry, limit = _DICTIONARY_GDN37_STREAMED, 8\n'
         '    if family == "gdn38":\n        registry, limit = _DICTIONARY_GDN38_STREAMED, 8')
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn38'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6(
                            "qkvz", hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, family="gdn38")
""" + anchor)
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn38_output'
    edit("target/linear.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn38")
""" + anchor)
    edit("target/hyperconnection.py", "34, 35, 37) for branch", "34, 35, 37, 38) for branch")
elif sys.argv[3:] == ["--dictionary-block-thirty-seven-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"frontier35.", "qsa35."))):',
         '"frontier35.", "qsa35.", "frontier37.", "gdn37.", "layer37."))):')
    edit(path, '_DICTIONARY_QSA35_STREAMED = {}',
         '_DICTIONARY_QSA35_STREAMED = {}\n_DICTIONARY_GDN37_STREAMED = {}')
    edit(path, '"gdn33", "writer-gdn33", "writer-gdn34-out"):\n        shapes',
         '"gdn33", "writer-gdn33", "writer-gdn34-out", "gdn37"):\n        shapes')
    edit(path, '"gdn32", "gdn33") else 56 * 1024',
         '"gdn32", "gdn33", "gdn37") else 56 * 1024')
    edit(path, '        registry, limit = _DICTIONARY_QSA35_STREAMED, 8',
         '        registry, limit = _DICTIONARY_QSA35_STREAMED, 8\n'
         '    if family == "gdn37":\n        registry, limit = _DICTIONARY_GDN37_STREAMED, 8')
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_gdn37'
    edit("target/qwen_gdn_linear_attn.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6(
                            "qkvz", hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, family="gdn37")
""" + anchor)
    anchor = '                    if tail_layer == 38:\n                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn38_output'
    edit("target/linear.py", anchor, """                    if tail_layer == 37:
                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn37")
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-thirty-four-writer":
    plan = Path(sys.argv[4])
    prefix = "writer-gdn34-out-rank1"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    cell = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != 4096 or cell["rank"] != 1
            or cell["family"] != "writer-gdn34-out" or cell["positions"] != [44]
            or cell["width"] != 2048 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
        raise ValueError("Block 34 writer plan failed scope or payload validation")
    names = []
    for suffix, data in (("manifest", manifest), ("raw", raw),
                         ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        target = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o600)
        records.append(target)
        names.append(target.name)
    anchor = '"block35-qkv-rank1.seal",'
    edit("gate/run_resident_panels.py", anchor,
         anchor + " " + ", ".join(json.dumps(name) for name in names) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'if family == "writer-qsa31" and rank != 0:',
         'if (family == "writer-qsa31" and rank != 0) or (family == "writer-gdn34-out" and rank != 1):')
    edit(path, '"writer-gdn33": (6144, "qkvz")}[family]',
         '"writer-gdn33": (6144, "qkvz"), "writer-gdn34-out": (2048, "out")}[family]')
    anchor = '                            "out", input_parallel, self.weight, output_parallel, family="writer-gdn34-out")'
    edit("target/linear.py", anchor, anchor + """

                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                        output_parallel = apply_dictionary_writer_gdn5(
                            input_parallel, output_parallel, family="writer-gdn34-out")
""".rstrip())
elif sys.argv[3:] == ["--dictionary-block-thirty-four-writer-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_WRITER_FRONTIER_SITES = {",
         '_WRITER_FRONTIER_SITES = {\n    "gdn34.out_input",')
    edit(path, '_DICTIONARY_QSA35_WRITERS = set()',
         '_DICTIONARY_QSA35_WRITERS = set()\n_DICTIONARY_GDN34_WRITERS = set()')
    edit(path, '"writer-qsa35", "writer-qsa35-out")\n    if writer:',
         '"writer-qsa35", "writer-qsa35-out", "writer-gdn34-out")\n    if writer:')
    edit(path, '"gdn33", "writer-gdn33"):\n        shapes',
         '"gdn33", "writer-gdn33", "writer-gdn34-out"):\n        shapes')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_QSA35_WRITERS, 8',
         '            writer_frames, writer_limit = _DICTIONARY_QSA35_WRITERS, 8\n'
         '        if family == "writer-gdn34-out":\n'
         '            writer_frames, writer_limit = _DICTIONARY_GDN34_WRITERS, 4')
    anchor = '                    if tail_layer == 33:\n                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6'
    edit("target/linear.py", anchor, """                    if tail_layer == 34:
                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        observe_target_layer("gdn34.out_input", input_parallel)
                        capture_dictionary_mlp6(
                            "out", input_parallel, self.weight, output_parallel, family="writer-gdn34-out")
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-thirty-four-writer-internals"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    *(f"frontier34.{kind}" for kind in
      ("residual", "block", "injection", "attention_input", "attention_return", "mlp_input")),
    *(f"gdn34.{kind}" for kind in
      ("qkvz_input", "qkvz_raw", "conv", "recurrent", "normalized", "out_local", "out_reduced")),
    *(f"layer34.{branch}_hc_{kind}" for branch in ("attn", "mlp") for kind in
      ("block_in", "injection_in", "residual_in", "norm", "down", "silu", "up", "residual_out")),
""".rstrip())
    path = "target/qwen4-model.py"
    source = (new / path).read_text()
    anchor = "if self.layer_idx in (35, 36, 37, 38):"
    if source.count(anchor) != 4:
        raise ValueError("Block 34 frontier anchors changed")
    edit(path, source, source.replace(anchor, "if self.layer_idx in (34, 35, 36, 37, 38):"))
    edit("target/hyperconnection.py", "28, 30, 31, 35, 37) for branch",
         "28, 30, 31, 34, 35, 37) for branch")
elif sys.argv[3:] == ["--dictionary-block-thirty-five-writer-lineage"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'for layer in range(32)\n      for kind in ("residual", "block", "injection"))',
         'for layer in range(35)\n      for kind in ("residual", "block", "injection"))')
    edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    *(f"frontier{layer}.{kind}" for layer in (32, 35)
      for kind in ("residual", "block", "injection", "attention_input", "attention_return")),
    *(f"gdn{layer}.{kind}" for layer in (32, 33)
      for kind in ("qkvz_input", "qkvz_raw", "conv", "recurrent", "normalized", "out_local", "out_reduced")),
    *(f"layer35.attn_hc_{kind}" for kind in
      ("block_in", "injection_in", "residual_in", "down", "up", "residual_out")),
""".rstrip())
    anchor = '            if layer_idx < 32:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier'
    edit("target/qwen4-model.py", anchor, anchor.replace("layer_idx < 32", "layer_idx < 35"))
elif sys.argv[3:] == ["--dictionary-block-thirty-five-cache"]:
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def capture_dictionary_qsa7_read(")
    end = source.index("\n\ndef ", start + 1)
    original = source[start:end]
    shared = original.replace("owners, output):", "owners, output, *, number=7):", 1)
    shared = shared.replace("    directory, packet =", """    if number not in (7, 35):
        raise ValueError("unsupported QSA cache capture layer")
    reads = _DICTIONARY_QSA7_READS if number == 7 else _DICTIONARY_QSA35_READS
    directory, packet =""", 1)
    shared = shared.replace("step in _DICTIONARY_QSA7_READS", "step in reads")
    shared = shared.replace("len(_DICTIONARY_QSA7_READS)", "len(reads)")
    shared = shared.replace("_DICTIONARY_QSA7_READS.add(step)", "reads.add(step)")
    shared = shared.replace('f"dictionary-qsa7-cache-', 'f"dictionary-qsa{number}-cache-')
    edit(path, original, "_DICTIONARY_QSA35_READS = set()\n\n\n" + shared)
    anchor = '            raise ValueError("missing authenticated QSA7 cache reads")'
    edit(path, anchor, anchor + """
        if _DICTIONARY_QSA35_READS != set(_DICTIONARY_PLACEMENTS):
            raise ValueError("missing authenticated QSA35 cache reads")
""".rstrip())
    anchor = '        if ".layers.7." in layer.layer_name:'
    edit("target/qsa.py", anchor, """        if ".layers.35." in layer.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa7_read

            capture_dictionary_qsa7_read(
                query[:num_tokens], key_cache, value_cache, logical_indices,
                attn_metadata.block_table, token_to_req, output[:num_tokens], number=35)
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-thirty-five-writer-boundaries"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    "qsa35.input", "qsa35.raw-qkv", "qsa35.projection-input", "qsa35.out_local",
""".rstrip())
elif sys.argv[3:] == ["--dictionary-block-thirty-five-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_WRITER_FRONTIER_SITES = {", """_WRITER_FRONTIER_SITES = {
    "qsa35.input", "qsa35.raw-qkv", "qsa35.projection-input", "qsa35.out_local",
""".rstrip())
    edit(path, '"layer33.", "gdn33."))):',
         '"layer33.", "gdn33.", "layer35.", "frontier35.", "qsa35."))):')
    edit(path, '_DICTIONARY_QSA27_STREAMED = {}',
         '_DICTIONARY_QSA27_STREAMED = {}\n_DICTIONARY_QSA35_STREAMED = {}\n_DICTIONARY_QSA35_WRITERS = set()')
    edit(path, '"writer-qsa31-out", "writer-gdn33")\n    if writer:',
         '"writer-qsa31-out", "writer-gdn33", "writer-qsa35", "writer-qsa35-out")\n    if writer:')
    edit(path, '        registry, limit = _DICTIONARY_QSA27_STREAMED, 8',
         '        registry, limit = _DICTIONARY_QSA27_STREAMED, 8\n'
         '    if family == "qsa35":\n        registry, limit = _DICTIONARY_QSA35_STREAMED, 8')
    edit(path, '            writer_frames, writer_limit = _DICTIONARY_QSA31_WRITERS, 8',
         '            writer_frames, writer_limit = _DICTIONARY_QSA31_WRITERS, 8\n'
         '        if family in ("writer-qsa35", "writer-qsa35-out"):\n'
         '            writer_frames, writer_limit = _DICTIONARY_QSA35_WRITERS, 8')
    anchor = '                    from vllm.v1.worker.gpu.radiance_grouped_observer import replay_prepared_qsa35'
    edit("target/qsa.py", anchor, """                    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                    for family in ("qsa35", "writer-qsa35"):
                        capture_dictionary_mlp6(
                            "qkv", hidden_states, self.qkv_proj.weight, qkv, family=family)
""" + anchor)
    anchor = '                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_qsa35_output'
    edit("target/linear.py", anchor, """                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        for family in ("qsa35", "writer-qsa35-out"):
                            capture_dictionary_mlp6(
                                "out", input_parallel, self.weight, output_parallel, family=family)
""" + anchor)
    edit("target/hyperconnection.py", "28, 30, 31, 37) for branch",
         "28, 30, 31, 35, 37) for branch")
elif sys.argv[3:] in (["--dictionary-block-two-frontier"], ["--coalescing-block-two-frontier"]):
    path = "gate/radiance_grouped_observer.py"
    coalescing = sys.argv[3] == "--coalescing-block-two-frontier"
    prefix = '"successor.layer0.", "gdn0.", "ple1.", "layer1.", "gdn1.", "hc1.", "attn_hc1."'
    if not coalescing:
        prefix += ', "mlp1."'
    edit(path, f'site.startswith(({prefix}))',
         f'site.startswith(({prefix}, "layer2.", "gdn.", "attn_hc2.", "mlp_hc2."))')
    anchor = 'def captures_layer2_boundary():\n    directory = _observer_directory()'
    marker = "target-heldout-event" if coalescing else "dictionary-placement.manifest"
    edit(path, anchor, anchor + f"""
    if directory and (Path(directory) / "{marker}").is_file():
        return _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None""")
    path = "target/qwen4-model.py"
    for old_site in ("input", "prior_block", "prior_injection", "after_ple", "pre_mix_block",
                     "pre_mix_injection", "attention_residual", "attention_injection",
                     "mlp_injection", "mlp_residual", "mlp_result"):
        anchor = f'            observe_target_layer("{old_site}",'
        lines = [line for line in (new / path).read_text().splitlines()
                 if line.lstrip().startswith(anchor.lstrip())]
        if len(lines) != 1:
            raise ValueError(f"expected one block-two model tap for {old_site}")
        line = lines[0]
        variable = line.rsplit(", ", 1)[1][:-1]
        indentation = line[:len(line) - len(line.lstrip())]
        edit(path, line, line + f'\n{indentation}if {variable} is not None:\n'
             f'{indentation}    observe_target_layer("layer2.{old_site}", {variable})')
    path = "target/hyperconnection.py"
    source = (new / path).read_text()
    start = source.index("    def combine_and_mix(")
    end = source.index("\n    def ", start + 5)
    combine = source[start:end]
    anchor = '        trace_hc1 = self.input_mix_weight_up.prefix.endswith('
    if combine.count(anchor) != 1:
        raise ValueError("block-two HyperConnection trace anchor changed")
    updated = combine.replace(anchor, """        block2_site = next(
            (site for branch, site in (("attn", "attn_hc2."), ("mlp", "mlp_hc2."))
             if self.input_mix_weight_up.prefix.endswith(f".layers.2.{branch}_hyper_connection.input_mix_weight_up")),
            None,
        )
        if block2_site:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer(block2_site + "residual_in", hidden_states)
            observe_target_layer(block2_site + "block_in", prev_block_output)
            observe_target_layer(block2_site + "injection_in", prev_injection)
""" + anchor, 1)
    for anchor, extra in (
        ('        if trace_hc1:\n            observe_target_layer("hc1.residual_out", hidden_states)',
         '        if block2_site:\n            observe_target_layer(block2_site + "residual_out", hidden_states)\n'
         '            observe_target_layer(block2_site + "norm", xn)\n'),
        ('            down_and_injection = self.input_mix_weight_down_block_inject(xn)',
         ''),
        ('        if trace_hc1:\n            observe_target_layer("hc1.up", gate)',
         '        if block2_site:\n            observe_target_layer(block2_site + "silu", lowrank)\n'
         '            observe_target_layer(block2_site + "up", gate)\n'),
    ):
        if updated.count(anchor) != 1:
            raise ValueError(f"block-two trace anchor changed: {anchor}")
        if extra:
            updated = updated.replace(anchor, extra + anchor, 1)
        else:
            updated = updated.replace(anchor, anchor + '\n            if block2_site:\n'
                                      '                observe_target_layer(block2_site + "down_packed", down_and_injection)', 1)
    edit(path, combine, updated)
elif len(sys.argv) == 5 and sys.argv[3] == "--coalescing-block-two-qkvz-apply":
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    manifest = (plan / "gdn2-reference.json").read_bytes()
    if len(manifest) > 8192:
        raise ValueError("oversized Block 2 projection manifest")
    cells = json.loads(manifest)
    payloads = {"gdn2-reference.manifest": manifest,
                "gdn2-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"gdn2-reference-rank-{rank}.raw"
        payload = (plan / name).read_bytes()
        if len(payload) != 4 * 6144 * 2 or hashlib.sha256(payload).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("Block 2 reference failed authentication")
        payloads[name] = payload
    for name, payload in payloads.items():
        file = directory / name
        file.write_bytes(payload)
        file.chmod(0o600)
        records.append(file)
    anchor = '"prefill-gdn0-rank-1.raw"}:'
    edit("gate/run_resident_panels.py", anchor,
         '"prefill-gdn0-rank-1.raw", ' + ", ".join(json.dumps(name) for name in payloads) + '}:')
    anchor = "def observe_target_verifier("
    edit("gate/radiance_grouped_observer.py", anchor, """def apply_coalescing_gdn2_qkvz(inputs, weight, output):
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return output
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None or not (root / "packet-enabled").is_file():
        return output
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step, rows = (packet[k] for k in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    manifest = (root / "gdn2-reference.manifest").read_bytes()
    if len(manifest) > 8192 or hashlib.sha256(manifest).hexdigest() != (root / "gdn2-reference.seal").read_text():
        raise ValueError("Block 2 causal manifest failed authentication")
    cell = json.loads(manifest)[str(rank)]
    ids = _PACKET_ARENA[step, 0, start:stop].tolist()
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    witness = dict(positions=[32, 33, 34, 35], input_hmac=_token_hmac(key, ids),
                   proposal_hmac=packet["proposal_hmac"][slot], seed_hmac=_token_hmac(key, ids[:1]))
    if (witness != cell["witness"] or stop - start != 4 or inputs.shape != (rows, 2048)
            or weight.shape != (6144, 2048) or output.shape != (rows, 6144)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))
            or digest(inputs[start:stop]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(output[start:stop]) != cell["stock_by_step"][str(step)]):
        raise ValueError("Block 2 causal operand, stock result, or witness changed")
    raw = (root / f"gdn2-reference-rank-{rank}.raw").read_bytes()
    if len(raw) != 4 * 6144 * 2 or hashlib.sha256(raw).hexdigest() != cell["exact_sha256"]:
        raise ValueError("Block 2 exact packed rows failed authentication")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 6144)
    effective = output.clone()
    effective[start:stop].copy_(exact.to(output.device))
    if not torch.equal(effective[:start], output[:start]) or not torch.equal(effective[stop:], output[stop:]):
        raise ValueError("Block 2 projection intervention changed a peer")
    with (root / f"coalescing-gdn2-causal-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                       effective_sha256=digest(effective[start:stop])), stream)
    return effective


""" + anchor)
    for inputs, output, indent in (
        ("hidden_states", "projected_states_qkvz", " " * 16),
        ("qkvz_in", "mixed_qkvz", " " * 12),
    ):
        anchor = f"{indent}capture_coalescing_gdn2_qkvz({inputs}, self.in_proj_qkvz.weight, {output})"
        edit("target/qwen_gdn_linear_attn.py", anchor, anchor + f"""
{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_coalescing_gdn2_qkvz

{indent}{output} = apply_coalescing_gdn2_qkvz({inputs}, self.in_proj_qkvz.weight, {output})
""")
elif sys.argv[3:] == ["--coalescing-block-two-prefill-writer"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '    global _GDN1_PREFILL_OPERAND_BYTES\n    directory = _observer_directory()'
    edit(path, anchor, anchor + """
    block2 = phase.startswith("layer2.") and layer.prefix.endswith(".layers.2.linear_attn")""")
    edit(path, 'or (not phase.startswith("layer0.") and not layer.prefix.endswith(".layers.1.linear_attn"))',
         'or (not block2 and not phase.startswith("layer0.") and not layer.prefix.endswith(".layers.1.linear_attn"))')
    anchor = '    if state is not None and state.shape[0] != slots.numel():'
    edit(path, anchor, """    if block2:
        boundaries = starts.tolist()
        candidates = [(i, lo, hi) for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])) if hi - lo == 32]
        if not candidates:
            return
        (i, lo, hi), = candidates
        sliced = {}
        for key, value in operands.items():
            if value.shape[0] == boundaries[-1]:
                sliced[key] = value[lo:hi]
            elif value.ndim >= 2 and value.shape[0] == 1 and value.shape[1] == boundaries[-1]:
                sliced[key] = value[:, lo:hi]
            else:
                raise ValueError(f"unexpected Block 2 prefill token axis for {key}")
        operands = sliced
        state = None if state is None else state[i:i + 1]
        slots, starts = slots[i:i + 1], starts[i:i + 2] - lo
""" + anchor)
    edit(path, '    if phase in ("layer0.projection", "layer0.kernel"):', '    if phase in ("layer0.projection", "layer0.kernel", "layer0.recurrent", "layer0.out_projection"):')
    edit(path, 'phase="layer0.projection" if layer.prefix.endswith(".layers.0.linear_attn") else "projection",',
         'phase={"0": "layer0.projection", "2": "layer2.projection"}.get(layer.prefix.split(".")[-2], "projection"),')
    anchor = "def _drain_gdn1_prefill_writes(root):"
    edit(path, anchor, """_GDN2_PREFILL_WRITES = []


def observe_gdn2_prefill_write(layer, conv, recurrent, final_state, slots, starts):
    global _GDN1_PREFILL_WRITE_BYTES
    directory = _observer_directory()
    if (not directory or not layer.prefix.endswith(".layers.2.linear_attn")
            or not (Path(directory) / "packet-enabled").is_file()):
        return
    boundaries = starts.tolist()
    candidates = [i for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])) if hi - lo == 32]
    if not candidates:
        return
    i, = candidates
    slot = int(slots[i].item())
    if not 0 < slot < min(conv.shape[0], recurrent.shape[0]):
        raise ValueError("Block 2 prefill writer slot is outside native state storage")
    history = conv[slot, ..., :layer.conv1d.weight.size(-1) - 1]
    produced, stored = final_state[i], recurrent[slot]
    size = sum(t.numel() * t.element_size() for t in (history, produced, stored))
    if _GDN1_PREFILL_WRITE_BYTES + size > 32 * 1024**2:
        raise ValueError("native prefill writer capture exceeds fixed byte budget")
    _GDN1_PREFILL_WRITE_BYTES += size
    _GDN2_PREFILL_WRITES.append((len(_PACKET_RECORDS), slot, history.detach().clone(),
                                produced.detach().clone(), stored.detach().clone()))


def _drain_gdn2_prefill_writes(root):
    import torch

    rank = _PACKET_RECORDS[0]["rank"]
    records = []
    for step, slot, history, produced, stored in _GDN2_PREFILL_WRITES:
        hashes = [hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                  for t in (history, produced, stored)]
        records.append(dict(next_step=step, slot=slot, history_sha256=hashes[0],
                            produced_sha256=hashes[1], stored_sha256=hashes[2]))
    with (root / f"gdn2-prefill-writer-rank-{rank}.json").open("x") as stream:
        json.dump(records, stream)


""" + anchor)
    anchor = "        _drain_gdn1_prefill_writes(root)"
    edit(path, anchor, anchor + "\n        _drain_gdn2_prefill_writes(root)")
    path = "target/qwen_gdn_linear_attn.py"
    for indent in ("            ", "        "):
        hook = "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_projection"
        original = 'if self.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn")):'
        replacement = 'if self.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn", ".layers.2.linear_attn")):'
        edit(path, "\n" + indent + original + "\n" + indent + "    " + hook,
             "\n" + indent + replacement + "\n" + indent + "    " + hook)
    edit(path, 'phase="layer0.kernel" if self.prefix.endswith(".layers.0.linear_attn") else "kernel",',
         'phase={"0": "layer0.kernel", "2": "layer2.kernel"}.get(self.prefix.split(".")[-2], "kernel"),')
    anchor = "                                       attn_metadata.prefill_query_start_loc)\n            if self.use_replayssm"
    edit(path, anchor, """                                       attn_metadata.prefill_query_start_loc)
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn2_prefill_write

            observe_gdn2_prefill_write(self, conv_state, ssm_state, last_recurrent_state,
                                       prefill_state_indices, attn_metadata.prefill_query_start_loc)
            if self.use_replayssm""")
elif sys.argv[3:] == ["--coalescing-block-two-writer-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    block2 = phase.startswith("layer2.") and layer.prefix.endswith(".layers.2.linear_attn")',
         '    focal_only = (phase.startswith("layer2.") and layer.prefix.endswith(".layers.2.linear_attn"))\n'
         '    focal_only = focal_only or phase.startswith("frontier.")')
    edit(path, 'or (not block2 and not phase.startswith("layer0.")', 'or (not focal_only and not phase.startswith("layer0.")')
    edit(path, "    if block2:\n        boundaries = starts.tolist()", "    if focal_only:\n        boundaries = starts.tolist()")
    path = "target/qwen4-model.py"
    for phase, marker, tensor in (
        ("layer0.mlp_input", "successor.layer0.mlp.input", "block_input"),
        ("layer1.before_ple", "ple1.before", "hidden_states"),
        ("layer1.after_ple", "ple1.after", "hidden_states"),
        ("layer1.attention_input", "layer1.attention_input", "block_input"),
        ("layer1.attention_result", "layer1.attention_result", "attn_out"),
        ("layer1.mlp_input", "layer1.mlp_input", "block_input"),
    ):
        anchor = f'observe_target_layer("{marker}", {tensor})'
        line, = [line for line in (new / path).read_text().splitlines() if line.strip() == anchor]
        indent = line[:len(line) - len(line.lstrip())]
        edit(path, line, line + "\n" + indent +
             f'observe_prefill_decoder_boundary(self.linear_attn, "frontier.{phase}", hidden={tensor})')
    anchor = "        return hidden_states, mlp_out, injection"
    edit(path, anchor, """        if self.layer_idx in (0, 1):
            observe_prefill_decoder_boundary(self.linear_attn, f"frontier.layer{self.layer_idx}.mlp_result",
                                             hidden=mlp_out)
""" + anchor)
elif sys.argv[3:] == ["--coalescing-block-two-writer-mid-block"]:
    path = "target/qwen4-model.py"
    for phase, tensor in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                          ("mlp_input", "block_input")):
        tap = f'observe_prefill_decoder_boundary(self.linear_attn, "frontier.layer1.{phase}", hidden={tensor})'
        edit(path, "                " + tap, "            " + tap)
elif sys.argv[3:] == ["--coalescing-prefill-gdn1-output"]:
    path = "gate/radiance_grouped_observer.py"
    pattern = 'phase == "layer0.out_projection" and end - begin == 32'
    edit(path, pattern, 'phase == "frontier.layer1.out_projection" and end - begin == 32')
    edit(path, 'f"gdn0-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn1-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    edit(path, 'def retain_prefill_gdn0_weight(weight):', 'def retain_prefill_projection_weight(weight):')
    path = "target/linear.py"
    # This descendant captures the Block 1 weight only. The Block 0
    # causal substitution authenticates its own weight separately.
    edit(path, """                from vllm.v1.worker.gpu.radiance_grouped_observer import retain_prefill_gdn0_weight

                retain_prefill_gdn0_weight(self.weight)
""", "")
    anchor = '        trace_gdn_eight = self.prefix.endswith(".layers.8.linear_attn.out_proj")'
    edit(path, anchor, """        if self.prefix.endswith(".layers.1.linear_attn.out_proj"):
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            context = get_forward_context()
            layer = context.no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight)
                observe_prefill_decoder_boundary(layer, "frontier.layer1.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""" + anchor)
    anchor = '            if self.prefix.endswith(".layers.0.linear_attn"):\n'
    path = "target/qwen_gdn_linear_attn.py"
    snippet = anchor + """                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="layer0.recurrent", output=core_attn_out_non_spec,
                )
"""
    edit(path, snippet, snippet.replace(".layers.0.linear_attn", ".layers.1.linear_attn")
                       .replace("layer0.recurrent", "frontier.layer1.recurrent"))
elif (len(sys.argv) == 5 and sys.argv[3] in ("--coalescing-prefill-gdn1-apply", "--coalescing-prefill-gdn2-apply")
      or len(sys.argv) == 6 and sys.argv[3] == "--coalescing-prefill-gdn4-live-family"):
    block = {"--coalescing-prefill-gdn1-apply": 1, "--coalescing-prefill-gdn2-apply": 2,
             "--coalescing-prefill-gdn4-live-family": 4}[sys.argv[3]]
    prefix = f"prefill-gdn{block}"
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    manifest = (plan / f"{prefix}-reference.json").read_bytes()
    if len(manifest) > 16384:
        raise ValueError("oversized Block 1 prefill manifest")
    cells = json.loads(manifest)
    payloads = {f"{prefix}-reference.manifest": manifest,
                f"{prefix}-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        raw = (plan / f"rank-{rank}.raw").read_bytes()
        if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("Block 1 prefill reference payload failed authentication")
        payloads[f"{prefix}-rank-{rank}.raw"] = raw
    for name, content in payloads.items():
        file = directory / name
        file.write_bytes(content)
        file.chmod(0o600)
        records.append(file)
    allowlist_end = {1: '"gdn2-reference-rank-1.raw"', 2: '"prefill-decoder-census"',
                     4: '"prefill-gdn2-rank-1.raw"'}[block]
    edit("gate/run_resident_panels.py", allowlist_end + '}:',
         allowlist_end + ', ' + ", ".join(json.dumps(name) for name in payloads) + '}:')
    path = "gate/radiance_grouped_observer.py"
    if block == 1:
        edits = (
            ('def apply_gdn0_prefill_reference(layer, inputs, weight, output):',
             'def apply_gdn0_prefill_reference(layer, inputs, weight, output, *, block=0):'),
            ('(root / "prefill-gdn0-reference.seal")', '(root / f"prefill-gdn{block}-reference.seal")'),
            ('(root / "prefill-gdn0-reference.manifest")', '(root / f"prefill-gdn{block}-reference.manifest")'),
            ('f"prefill-gdn0-rank-{rank}.raw"', 'f"prefill-gdn{block}-rank-{rank}.raw"'),
            ('f"prefill-gdn0-causal-rank-{rank}-step-{step:03}.json"',
             'f"prefill-gdn{block}-causal-rank-{rank}-step-{step:03}.json"'),
        )
        source = (new / path).read_text()
        start = source.index("def apply_gdn0_prefill_reference(")
        end = source.index("\n\ndef ", start)
        original = source[start:end]
        updated = original
        for prior, replacement in edits:
            if prior not in updated:
                raise ValueError(f"prefill reference anchor changed: {prior}")
            updated = updated.replace(prior, replacement)
        edit(path, original, updated)
    anchor = f"""                observe_prefill_decoder_boundary(layer, "frontier.layer{block}.out_projection",
                                                 normalized=input_parallel, local=output_parallel)"""
    edit("target/linear.py", anchor, anchor + f"""
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference

                output_parallel = apply_gdn0_prefill_reference(layer, input_parallel, self.weight,
                                                              output_parallel, block={block})
""")
    if block == 4:
        backend = Path(sys.argv[5])
        for name in ("bf16_experimental_backend.py", "bf16_certified_digit_pipeline.py"):
            destination = new / "gate" / name
            shutil.copy2(backend / name, destination)
            records.append(destination)
            anchor = ' -v "$context/../gate/successor_gdn_staged_holdout.py:'
            edit("target/launch.sh", anchor,
                 f' -v "$context/../gate/{name}:/usr/local/lib/python3.14/dist-packages/{name}:ro" '
                 + chr(92) + "\n" + anchor)
        anchor = "def apply_gdn0_prefill_reference(layer, inputs, weight, output, *, block=0):"
        edit(path, anchor, """_PREFILL_GDN_SHARED = {}


def compute_prefill_gdn_output(weight, inputs):
    import torch
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    device = weight.device
    cached = _PREFILL_GDN_SHARED.get(device)
    created = cached is None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    if created:
        descriptor = Descriptor(CertifiedArithmetic.STAGED, 2048, 2048,
                                fallback_capacity=32 * 2048 // 8)
        if descriptor.workspace_bytes(32) > 16 * 1024**2:
            raise ValueError("prefill shared projection exceeds the fixed workspace budget")
        plan = PreparedProjection(descriptor, weight, 32)
    else:
        plan, prior_weight = cached
        if prior_weight != weight.data_ptr():
            plan.repack_weights(weight)
    _PREFILL_GDN_SHARED[device] = plan, weight.data_ptr()
    result = plan.run(inputs.contiguous())
    end.record()
    return result, start, end, plan.workspace_bytes, created


""" + anchor)
        edit(path, """    effective[start:end].copy_(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                               .view(32, 2048).to(output.device))""",
             """    calculated, begin, done, workspace, created = compute_prefill_gdn_output(weight, inputs[start:end])
    if digest(calculated) != cell["exact_sha256"]:
        raise ValueError("shared live prefill projection disagrees with the independent CPU certificate")
    effective[start:end].copy_(calculated)""")
        edit(path, '                   effective_sha256=digest(effective[start:end]))',
             '                   effective_sha256=digest(effective[start:end]), computed_from_live_operands=True,\n'
             '                   workspace_bytes=workspace, created_workspace=created, gpu_ms=begin.elapsed_time(done))')

elif sys.argv[3:] == ["--coalescing-prefill-gdn1-rejection-receipt"]:
    anchor = '        raise ValueError("GDN causal operand, stock result, or witness changed")'
    edit("gate/radiance_grouped_observer.py", anchor, """        failures = [name for name, value in witness.items() if value != plan["witness"][name]]
        if plan["positions"] != [32, 33, 34, 35]:
            failures.append("reference_positions")
        if (inputs.shape != (rows, 2048) or output.shape != (rows, 2048) or weight.shape != (2048, 2048)
                or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, output, weight))):
            failures.append("descriptor")
        else:
            if digest(inputs[start:stop]) != plan["input_sha256"]:
                failures.append("projection_input")
            if digest(weight) != plan["weight_sha256"]:
                failures.append("checkpoint_weight")
            if digest(output[start:stop]) != plan["stock_by_step"][str(step)]:
                failures.append("stock_output")
        receipt = root / f"prefill-gdn1-verifier-rejected-rank-{packet['rank']}-step-{step:03}.json"
        if not receipt.exists():
            with receipt.open("x") as stream:
                json.dump(dict(rank=packet["rank"], step=step, slot=slot, rows=rows, failures=failures), stream)
""" + anchor)
elif sys.argv[3:] == ["--coalescing-prefill-producer-only"]:
    marker = new / "observer/panel-1/prefill-producer-only"
    marker.touch()
    records.append(marker)
    runner = "gate/run_resident_panels.py"
    edit(runner, '"prefill-gdn1-rank-1.raw"}:', '"prefill-gdn1-rank-1.raw", "prefill-producer-only"}:')
    edit(runner, 'panel, "--stock-peers", "--admission-dir", root / "admission",',
         'panel, "--prompt-end-peers" if (observer / "prefill-producer-only").is_file() else "--stock-peers",\n'
         '                     "--admission-dir", root / "admission",')
    anchor = '            if not (observer / f"packet-rank-{rank}-step-000.json").is_file():'
    edit(runner, anchor, """            receipt = (f"gdn2-prefill-writer-rank-{rank}.json" if (observer / "prefill-producer-only").is_file()
                       else f"packet-rank-{rank}-step-000.json")
            if not (observer / receipt).is_file():""")
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_prefill(batch, graph_mode):"
    edit(path, anchor, """_PREFILL_PRODUCER_STEPS = (3, 6, 12, 21)
_PREFILL_PRODUCER_RECORDS = []
_PREFILL_PRODUCER_STEP = -1


def admit_prefill_producer(batch, graph_mode):
    global _PREFILL_PRODUCER_STEP
    _PREFILL_PRODUCER_STEP = -1
    directory = _observer_directory()
    if not directory or not batch.has_prefill:
        return
    root = Path(directory)
    if not ((root / "prefill-producer-only").is_file() and (root / "packet-enabled").is_file()):
        return
    n = len(batch.req_ids)
    starts = [int(x) for x in batch.query_start_loc_np[:n + 1]]
    lengths = [hi - lo for lo, hi in zip(starts, starts[1:])]
    if 32 not in lengths:
        if lengths != [31]:
            raise ValueError("unexpected prefill outside the scoped producer pair")
        return
    ordinal = len(_PREFILL_PRODUCER_RECORDS)
    if (ordinal >= len(_PREFILL_PRODUCER_STEPS) or graph_mode != "NONE"
            or sorted(lengths) != ([32] if ordinal in (0, 3) else [31, 32])
            or any(batch.num_computed_prefill_tokens_np[:n])):
        raise ValueError("producer-only prefill geometry or chronology differs from the scoped pair")
    slot = lengths.index(32)
    lo, hi = starts[slot:slot + 2]
    ids = batch.input_ids[lo:hi].tolist()
    positions = batch.positions[lo:hi].tolist()
    if positions != list(range(32)):
        raise ValueError("producer-only prefill did not contain the complete focal history")
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    identity = _token_hmac(key, ids)
    if _PREFILL_PRODUCER_RECORDS and identity != _PREFILL_PRODUCER_RECORDS[0]["input_hmac"]:
        raise ValueError("producer-only request history changed across placements")
    _PREFILL_PRODUCER_STEP = _PREFILL_PRODUCER_STEPS[ordinal]
    _PREFILL_PRODUCER_RECORDS.append(dict(step=_PREFILL_PRODUCER_STEP, slot=slot, query_starts=starts,
                                         graph_mode=graph_mode, input_hmac=identity, positions=positions))


def observation_step():
    return _PREFILL_PRODUCER_STEP if _PREFILL_PRODUCER_RECORDS else len(_PACKET_RECORDS)


""" + anchor)
    edit(path, '    global _PREFILL_COUNTER\n    root = _observer_directory()',
         '    global _PREFILL_COUNTER\n    admit_prefill_producer(batch, graph_mode)\n    root = _observer_directory()')
    for label in ("_GDN1_PREFILL_WRITES", "_GDN1_PREFILL_OPERANDS", "_GDN2_PREFILL_WRITES"):
        edit(path, f"{label}.append((len(_PACKET_RECORDS),", f"{label}.append((observation_step(),")
    edit(path, "    step, rank = len(_PACKET_RECORDS), layer.tp_rank",
         "    step, rank = observation_step(), layer.tp_rank")
    edit(path, '    if (arm["slot"] != slot or arm["rows"] != end - start or inputs.shape != output.shape',
         '    if ((not (root / "prefill-producer-only").is_file() and arm["slot"] != slot)\n'
         '            or arm["rows"] != end - start or inputs.shape != output.shape')
    edit(path, "    rank = _PACKET_RECORDS[0][\"rank\"]\n    records = []\n    for next_step, slots, starts, states, backend, phase, operands",
         "    rank = _prefill_capture_rank()\n    records = []\n    for next_step, slots, starts, states, backend, phase, operands")
    edit(path, "    rank = _PACKET_RECORDS[0][\"rank\"]\n    records = []\n    for step, slot, history",
         "    rank = _prefill_capture_rank()\n    records = []\n    for step, slot, history")
    anchor = "def _drain_packet_capture(root):"
    edit(path, anchor, """def _prefill_capture_rank():
    import torch.distributed as dist

    return dist.get_rank()


""" + anchor)
    anchor = '    global _PACKET_DRAINED\n    if not _PACKET_RECORDS:'
    edit(path, anchor, """    global _PACKET_DRAINED
    if (root / "prefill-producer-only").is_file():
        if _PACKET_RECORDS or tuple(x["step"] for x in _PREFILL_PRODUCER_RECORDS) != _PREFILL_PRODUCER_STEPS:
            raise ValueError("producer-only drain did not observe exactly four prefills")
        _drain_gdn2_prefill_writes(root)
        _drain_gdn1_prefill_operands(root)
        with (root / f"prefill-producer-rank-{_prefill_capture_rank()}.json").open("x") as stream:
            json.dump(_PREFILL_PRODUCER_RECORDS, stream)
        _PACKET_DRAINED = True
        return
    if not _PACKET_RECORDS:""")
    anchor = '    if _PACKET_ARENA is None or _PACKET_DRAINED:'
    edit(path, anchor, """    if (root / "prefill-producer-only").is_file():
        return
""" + anchor)
elif sys.argv[3:] == ["--coalescing-prefill-decoder-census"]:
    marker = new / "observer/panel-1/prefill-decoder-census"
    marker.touch()
    records.append(marker)
    edit("gate/run_resident_panels.py", '"prefill-producer-only"}:',
         '"prefill-producer-only", "prefill-decoder-census"}:')
    anchor = "def _prefill_capture_rank():"
    edit("gate/radiance_grouped_observer.py", anchor, """_PREFILL_DECODER_RETURNS = {}
_PREFILL_DECODER_BYTES = 0


def observe_prefill_decoder_return(layer, output):
    global _PREFILL_DECODER_BYTES
    directory = _observer_directory()
    if not directory or _PREFILL_PRODUCER_STEP < 0:
        return
    root = Path(directory)
    if not ((root / "prefill-decoder-census").is_file() and (root / "packet-enabled").is_file()):
        return
    import torch

    item = _PREFILL_PRODUCER_RECORDS[-1]
    start, end = item["query_starts"][item["slot"]:item["slot"] + 2]
    if (output.ndim != 2 or output.shape[0] < end or output.shape[1] != 2048
            or output.dtype != torch.bfloat16 or end - start != 32):
        raise ValueError("unexpected 32-row decoder output layout")
    focal = output[start:end]
    size = focal.numel() * focal.element_size()
    key = (item["step"], layer)
    if key in _PREFILL_DECODER_RETURNS or _PREFILL_DECODER_BYTES + size > 24 * 1024**2:
        raise ValueError("decoder census exceeds the fixed capture budget")
    _PREFILL_DECODER_BYTES += size
    _PREFILL_DECODER_RETURNS[key] = focal.detach().clone()


def _drain_prefill_decoder_returns(root):
    import torch

    if set(_PREFILL_DECODER_RETURNS) != {(step, layer) for step in _PREFILL_PRODUCER_STEPS for layer in range(40)}:
        raise ValueError("decoder census did not capture all 40 output layers at all four placements")
    rank = _prefill_capture_rank()
    cells = []
    for (step, layer), output in sorted(_PREFILL_DECODER_RETURNS.items()):
        rows = output.cpu().contiguous().view(torch.uint8).numpy()
        cells.append(dict(step=step, layer=layer, row_sha256=[hashlib.sha256(row).hexdigest() for row in rows]))
    with (root / f"prefill-decoder-census-rank-{rank}.json").open("x") as stream:
        json.dump(cells, stream)


""" + anchor)
    anchor = '        _drain_gdn2_prefill_writes(root)\n        _drain_gdn1_prefill_operands(root)\n        with (root / f"prefill-producer-rank-'
    edit("gate/radiance_grouped_observer.py", anchor, """        _drain_gdn2_prefill_writes(root)
        _drain_gdn1_prefill_operands(root)
        if (root / "prefill-decoder-census").is_file():
            _drain_prefill_decoder_returns(root)
        with (root / f"prefill-producer-rank-""")
    anchor = "        return hidden_states, mlp_out, injection"
    edit("target/qwen4-model.py", anchor, """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_prefill_decoder_return

        observe_prefill_decoder_return(self.layer_idx, mlp_out)
""" + anchor)
elif sys.argv[3:] == ["--coalescing-prefill-gdn2-output"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    if phase in ("layer0.projection", "layer0.kernel", "layer0.recurrent", "layer0.out_projection"):',
         '    if phase in ("layer0.projection", "layer0.kernel", "layer0.recurrent", "layer0.out_projection",\n'
         '                 "projection", "kernel") or (phase.startswith("frontier.")\n'
         '                 and not phase.startswith("frontier.layer2.")\n'
         '                 and phase not in ("frontier.layer1.attention_result", "frontier.layer1.mlp_result")):')
    edit(path, 'phase == "frontier.layer1.out_projection" and end - begin == 32',
         'phase == "frontier.layer2.out_projection" and end - begin == 32')
    edit(path, 'f"gdn1-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn2-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    edit(path, 'if not layer.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn")):',
         'if not layer.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn", ".layers.2.linear_attn")):')
    path = "target/linear.py"
    edit(path, '                retain_prefill_projection_weight(self.weight)\n', '')
    edit(path, '                retain_prefill_projection_weight,\n', '')
    anchor = '            observe_target_layer("gdn.out_local", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight)
                observe_prefill_decoder_boundary(layer, "frontier.layer2.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
    path = "target/qwen_gdn_linear_attn.py"
    snippet = """            if self.prefix.endswith(".layers.1.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="frontier.layer1.recurrent", output=core_attn_out_non_spec,
                )
"""
    edit(path, snippet, snippet.replace(".layers.1.linear_attn", ".layers.2.linear_attn")
                       .replace("frontier.layer1.recurrent", "frontier.layer2.recurrent"))
    path = "target/qwen4-model.py"
    for phase, tensor in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                          ("mlp_input", "block_input")):
        anchor = f'                observe_target_layer("layer2.{phase}", {tensor})'
        edit(path, anchor, anchor + f'\n            observe_prefill_decoder_boundary(self.linear_attn, '
                                   f'"frontier.layer2.{phase}", hidden={tensor})')
elif sys.argv[3:] == ["--coalescing-prefill-gdn4-output"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith("frontier.layer2.")', 'and not phase.startswith("frontier.layer4.")')
    edit(path, 'phase == "frontier.layer2.out_projection" and end - begin == 32',
         'phase == "frontier.layer4.out_projection" and end - begin == 32')
    edit(path, 'f"gdn2-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn4-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    edit(path, 'if not layer.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn", ".layers.2.linear_attn")):',
         'if not layer.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn", ".layers.2.linear_attn", ".layers.4.linear_attn")):')
    path = "target/linear.py"
    edit(path, "                retain_prefill_projection_weight(self.weight)\n", "")
    anchor = '            observe_target_layer("gdn4.out_local", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight)
                observe_prefill_decoder_boundary(layer, "frontier.layer4.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
    path = "target/qwen_gdn_linear_attn.py"
    snippet = """            if self.prefix.endswith(".layers.2.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="frontier.layer2.recurrent", output=core_attn_out_non_spec,
                )
"""
    edit(path, snippet, snippet.replace(".layers.2.linear_attn", ".layers.4.linear_attn")
                       .replace("frontier.layer2.recurrent", "frontier.layer4.recurrent"))
    path = "target/qwen4-model.py"
    for phase, tensor in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                          ("mlp_input", "block_input")):
        anchor = f'            observe_target_layer("layer4.{phase}", {tensor})'
        edit(path, anchor, anchor + f'\n            observe_prefill_decoder_boundary(self.linear_attn, '
                                   f'"frontier.layer4.{phase}", hidden={tensor})')
elif sys.argv[3:] == ["--coalescing-prefill-combined-gdn-family-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith("frontier.qsa7.")',
         'and not phase.startswith(("frontier.layer8.", "frontier.layer9.", "frontier.layer10."))')
    edit(path, '".layers.5.linear_attn", ".layers.6.linear_attn")):',
         '".layers.5.linear_attn", ".layers.6.linear_attn", ".layers.8.linear_attn", '
         '".layers.9.linear_attn", ".layers.10.linear_attn")):')
    edit(path, "_GDN0_PREFILL_WEIGHT = None", "_GDN0_PREFILL_WEIGHT = {}")
    edit(path, "def retain_prefill_projection_weight(weight):", "def retain_prefill_projection_weight(weight, *, block):")
    edit(path, """    if _GDN0_PREFILL_WEIGHT is None:
        _GDN0_PREFILL_WEIGHT = weight.detach()
    elif _GDN0_PREFILL_WEIGHT.data_ptr() != weight.data_ptr():""", """    previous = _GDN0_PREFILL_WEIGHT.setdefault(block, weight.detach())
    if previous.data_ptr() != weight.data_ptr():""")
    edit(path, """            if phase == "frontier.qsa7.out-local" and end - begin == 32 and next_step in (3, 6, 12, 21):
                if _GDN0_PREFILL_WEIGHT is None:
                    raise ValueError("missing live Block 0 output weight")
                live = _GDN0_PREFILL_WEIGHT.cpu().contiguous().view(torch.uint8).numpy()""",
         """            if phase.endswith(".out_projection") and end - begin == 32 and next_step in (3, 6, 12, 21):
                block = int(phase.split(".")[1].removeprefix("layer"))
                if block not in _GDN0_PREFILL_WEIGHT:
                    raise ValueError("missing live rank-local output weight")
                live = _GDN0_PREFILL_WEIGHT[block].cpu().contiguous().view(torch.uint8).numpy()""")
    edit(path, 'f"qsa7-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn{block}-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    path = "target/linear.py"
    edit(path, "            retain_prefill_projection_weight(self.weight)\n", "")
    for block in (8, 9, 10):
        anchor = f'            observe_target_layer("gdn{block}.out_local", output_parallel)'
        edit(path, anchor, anchor + f"""
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight, block={block})
                observe_prefill_decoder_boundary(layer, "frontier.layer{block}.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
    recurrent = """            if self.prefix.endswith(".layers.6.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="frontier.layer6.recurrent", output=core_attn_out_non_spec,
                )
"""
    edit("target/qwen_gdn_linear_attn.py", recurrent,
         recurrent.replace("layer6", "layer8").replace(".layers.6.", ".layers.8."))
    for phase, tensor in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                          ("mlp_input", "block_input"), ("mlp_result", "mlp_out")):
        anchor = f'            observe_target_layer("layer8.{phase}", {tensor})'
        edit("target/qwen4-model.py", anchor, anchor + f'\n            observe_prefill_decoder_boundary('
             f'self.linear_attn, "frontier.layer8.{phase}", hidden={tensor})')
elif sys.argv[3:] == ["--coalescing-prefill-combined-qsa7-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith("frontier.layer6.")', 'and not phase.startswith("frontier.qsa7.")')
    edit(path, 'phase == "frontier.layer6.out_projection" and end - begin == 32',
         'phase == "frontier.qsa7.out-local" and end - begin == 32')
    edit(path, 'f"gdn6-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"qsa7-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    path = "target/linear.py"
    edit(path, "                retain_prefill_projection_weight(self.weight)\n", "")
    anchor = '            observe_target_layer("qsa7.out_local", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight)
            observe_early_prefill_residual("frontier.qsa7.out-local",
                                           normalized=input_parallel, local=output_parallel)
""")
    path = "target/qsa.py"
    anchor = '                observe_target_layer("qsa7." + stage, value)'
    edit(path, anchor, anchor + """
                if stage in ("input", "raw-qkv", "projection-input", "projection-output"):
                    from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

                    observe_early_prefill_residual(f"frontier.qsa7.{stage}", value=value)
""")
elif sys.argv[3:] == ["--coalescing-prefill-combined-block6-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith("frontier.layer5.")', 'and not phase.startswith("frontier.layer6.")')
    edit(path, 'phase == "frontier.layer5.out_projection" and end - begin == 32',
         'phase == "frontier.layer6.out_projection" and end - begin == 32')
    edit(path, 'f"gdn5-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn6-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    edit(path, '".layers.4.linear_attn", ".layers.5.linear_attn")):',
         '".layers.4.linear_attn", ".layers.5.linear_attn", ".layers.6.linear_attn")):')
    path = "target/linear.py"
    edit(path, "                retain_prefill_projection_weight(self.weight)\n", "")
    anchor = '            observe_target_layer("gdn6.out_local", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight)
                observe_prefill_decoder_boundary(layer, "frontier.layer6.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
    recurrent = """            if self.prefix.endswith(".layers.5.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="frontier.layer5.recurrent", output=core_attn_out_non_spec,
                )
"""
    edit("target/qwen_gdn_linear_attn.py", recurrent,
         recurrent.replace("layer5", "layer6").replace(".layers.5.", ".layers.6."))
    for phase, tensor in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                          ("mlp_input", "block_input"), ("mlp_result", "mlp_out")):
        anchor = f'            observe_target_layer("layer6.{phase}", {tensor})'
        edit("target/qwen4-model.py", anchor, anchor + f'\n            observe_prefill_decoder_boundary('
             f'self.linear_attn, "frontier.layer6.{phase}", hidden={tensor})')
    anchor = '            observe_target_layer("layer6.input", hidden_states)'
    edit("target/qwen4-model.py", anchor, anchor + """
            observe_prefill_decoder_boundary(self.linear_attn, "frontier.layer6.entry",
                                             residual=hidden_states, carried=prev_block_output,
                                             injection=prev_injection)""")
elif sys.argv[3:] == ["--coalescing-prefill-combined-block5-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and phase not in ("frontier.qsa3.projection-output", "frontier.layer4.out_projection", '
         '"frontier.early.layer3.return", "frontier.layer5.entry")',
         'and not phase.startswith("frontier.layer5.")')
    edit(path, 'phase == "frontier.layer4.out_projection" and end - begin == 32',
         'phase == "frontier.layer5.out_projection" and end - begin == 32')
    edit(path, 'f"gdn4-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn5-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    path = "target/linear.py"
    edit(path, """                retain_prefill_projection_weight(self.weight)
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference""",
         "                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference")
    anchor = '                observe_prefill_decoder_boundary(layer, "frontier.layer5.out_projection",'
    edit(path, anchor, "                retain_prefill_projection_weight(self.weight)\n" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] in ("--coalescing-prefill-qsa3-block4-reapply",
                                           "--coalescing-prefill-combined-block5-apply",
                                           "--coalescing-prefill-combined-block6-apply",
                                           "--coalescing-prefill-combined-block8-apply",
                                           "--coalescing-prefill-combined-block9-apply",
                                           "--coalescing-prefill-combined-block10-apply",
                                           "--coalescing-prefill-combined-block12-apply",
                                           "--coalescing-prefill-combined-block13-apply",
                                           "--coalescing-prefill-combined-block14-apply",
                                           "--coalescing-prefill-combined-block16-apply",
                                           "--coalescing-prefill-combined-block17-apply",
                                           "--coalescing-prefill-combined-block18-apply",
                                           "--coalescing-prefill-combined-block20-apply",
                                           "--coalescing-prefill-combined-block21-apply",
                                           "--coalescing-prefill-combined-block22-apply",
                                           "--coalescing-prefill-combined-block24-apply",
                                           "--coalescing-prefill-combined-block25-apply",
                                           "--coalescing-prefill-combined-block26-apply",
                                           "--coalescing-prefill-combined-block28-apply",
                                           "--coalescing-prefill-combined-block29-apply",
                                           "--coalescing-prefill-combined-block30-apply",
                                           "--coalescing-prefill-combined-block32-apply",
                                           "--coalescing-prefill-combined-block33-apply",
                                           "--coalescing-prefill-combined-block34-apply",
                                           "--coalescing-prefill-combined-block36-apply",
                                           "--coalescing-prefill-combined-block37-apply",
                                           "--coalescing-prefill-combined-block38-apply"):
    block = {"--coalescing-prefill-qsa3-block4-reapply": 4,
             "--coalescing-prefill-combined-block5-apply": 5,
             "--coalescing-prefill-combined-block6-apply": 6,
             "--coalescing-prefill-combined-block8-apply": 8,
             "--coalescing-prefill-combined-block9-apply": 9,
             "--coalescing-prefill-combined-block10-apply": 10,
             "--coalescing-prefill-combined-block12-apply": 12,
             "--coalescing-prefill-combined-block13-apply": 13,
             "--coalescing-prefill-combined-block14-apply": 14,
             "--coalescing-prefill-combined-block16-apply": 16,
             "--coalescing-prefill-combined-block17-apply": 17,
             "--coalescing-prefill-combined-block18-apply": 18,
             "--coalescing-prefill-combined-block20-apply": 20,
             "--coalescing-prefill-combined-block21-apply": 21,
             "--coalescing-prefill-combined-block22-apply": 22,
             "--coalescing-prefill-combined-block24-apply": 24,
             "--coalescing-prefill-combined-block25-apply": 25,
             "--coalescing-prefill-combined-block26-apply": 26,
             "--coalescing-prefill-combined-block28-apply": 28,
             "--coalescing-prefill-combined-block29-apply": 29,
             "--coalescing-prefill-combined-block30-apply": 30,
             "--coalescing-prefill-combined-block32-apply": 32,
             "--coalescing-prefill-combined-block33-apply": 33,
             "--coalescing-prefill-combined-block34-apply": 34,
             "--coalescing-prefill-combined-block36-apply": 36,
             "--coalescing-prefill-combined-block37-apply": 37,
             "--coalescing-prefill-combined-block38-apply": 38}[sys.argv[3]]
    plan = Path(sys.argv[4])
    prefix = f"prefill-gdn{block}"
    manifest = (plan / f"{prefix}-reference.json").read_bytes()
    if len(manifest) > 16384:
        raise ValueError("oversized sealed GDN prefill manifest")
    cells = json.loads(manifest)
    payloads = {f"{prefix}-reference.manifest": manifest,
                f"{prefix}-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        raw = (plan / f"rank-{rank}.raw").read_bytes()
        if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("sealed GDN prefill reference failed authentication")
        payloads[f"{prefix}-rank-{rank}.raw"] = raw
    for name, content in payloads.items():
        file = new / "observer/panel-1" / name
        if block == 4 and file not in records:
            raise ValueError("refreshed payload would replace an untracked file")
        if block >= 5:
            if file.exists():
                raise ValueError("new projection certificate collides with an existing file")
            records.append(file)
        file.write_bytes(content)
        file.chmod(0o600)
    if block >= 5:
        end = {5: '"prefill-qsa3-rank-1.raw"}:', 6: '"prefill-gdn5-rank-1.raw"}:',
               8: '"prefill-qsa7-rank-1.raw"}:', 9: '"prefill-gdn8-rank-1.raw"}:',
               10: '"prefill-gdn9-rank-1.raw"}:', 12: '"prefill-qsa11-rank-1.raw"}:',
               13: '"prefill-gdn12-rank-1.raw"}:', 14: '"prefill-gdn13-rank-1.raw"}:',
               16: '"prefill-qsa15-rank-1.raw"}:', 17: '"prefill-gdn16-rank-1.raw"}:', 18: '"prefill-gdn17-rank-1.raw"}:',
               20: '"prefill-qsa19-rank-1.raw"}:', 21: '"prefill-gdn20-rank-1.raw"}:', 22: '"prefill-gdn21-rank-1.raw"}:',
               24: '"prefill-qsa23-rank-1.raw"}:', 25: '"prefill-gdn24-rank-1.raw"}:', 26: '"prefill-gdn25-rank-1.raw"}:',
               28: '"prefill-qsa27-rank-1.raw"}:', 29: '"prefill-gdn28-rank-1.raw"}:', 30: '"prefill-gdn29-rank-1.raw"}:',
               32: '"prefill-qsa31-rank-1.raw"}:', 33: '"prefill-gdn32-rank-1.raw"}:', 34: '"prefill-gdn33-rank-1.raw"}:', 36: '"prefill-qsa35-rank-1.raw"}:', 37: '"prefill-gdn36-rank-1.raw"}:', 38: '"prefill-gdn37-rank-1.raw"}:'}[block]
        edit("gate/run_resident_panels.py", end, end[:-2] + ', ' +
             ", ".join(map(json.dumps, payloads)) + '}:')
    if block == 32:
        path = "gate/radiance_grouped_observer.py"
        edit(path, 'and not phase.startswith(("frontier.layer31.", "frontier.layer32.", "frontier.layer33."))',
             'and not phase.startswith(("frontier.layer32.", "frontier.layer33.", "frontier.layer34."))')
        edit(path, '".layers.32.linear_attn", ".layers.33.linear_attn")):',
             '".layers.32.linear_attn", ".layers.33.linear_attn", ".layers.34.linear_attn")):')
        path = "target/linear.py"
        edit(path, "                if tail_layer in (32, 33):", "                if tail_layer in (32, 33, 34):")
        anchor = """                        observe_prefill_decoder_boundary(layer, f"frontier.layer{tail_layer}.out_projection",
                                                         normalized=input_parallel, local=output_parallel)"""
        edit(path, anchor, anchor + """
                        if tail_layer == 32:
                            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference

                            output_parallel = apply_gdn0_prefill_reference(
                                layer, input_parallel, self.weight, output_parallel, block=tail_layer,
                            )
""")
    elif block == 33:
        edit("target/linear.py", "                        if tail_layer == 32:",
             "                        if tail_layer in (32, 33):")
    elif block == 36:
        anchor = "\n                        if tail_layer in (32, 33, 34):\n"
        edit("target/linear.py", anchor, anchor.replace("32, 33, 34", "32, 33, 34, 36"))
    elif block == 37:
        path = "gate/radiance_grouped_observer.py"
        edit(path, 'and not phase.startswith(("frontier.layer35.", "frontier.layer36.", "frontier.layer37."))',
             'and not phase.startswith(("frontier.layer37.", "frontier.layer38."))')
        edit(path, '".layers.36.linear_attn", ".layers.37.linear_attn")):',
             '".layers.36.linear_attn", ".layers.37.linear_attn", ".layers.38.linear_attn")):')
        path = "target/linear.py"
        capture = "\n                if tail_layer in (32, 33, 34, 36, 37):\n"
        apply_reference = "\n                        if tail_layer in (32, 33, 34, 36):\n"
        edit(path, capture, capture.replace("36, 37", "36, 37, 38"))
        edit(path, apply_reference, apply_reference.replace("34, 36", "34, 36, 37"))
    elif block == 38:
        anchor = "\n                        if tail_layer in (32, 33, 34, 36, 37):\n"
        edit("target/linear.py", anchor, anchor.replace("36, 37", "36, 37, 38"))
        anchor = '        trace_qsa31 = self.prefix.endswith(".layers.31.self_attn.o_proj")'
        edit("target/linear.py", anchor, """        if self.prefix.endswith(".layers.39.self_attn.o_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight, block=39)
            observe_early_prefill_residual("frontier.layer39.out_projection",
                                           normalized=input_parallel, local=output_parallel)
""" + anchor)
    elif block == 34:
        edit("target/linear.py", "                        if tail_layer in (32, 33):",
             "                        if tail_layer in (32, 33, 34):")
        anchor = '        trace_qsa31 = self.prefix.endswith(".layers.31.self_attn.o_proj")'
        edit("target/linear.py", anchor, """        if self.prefix.endswith(".layers.35.self_attn.o_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight, block=35)
            observe_early_prefill_residual("frontier.layer35.out_projection",
                                           normalized=input_parallel, local=output_parallel)
""" + anchor)
    else:
        anchor = f"""                observe_prefill_decoder_boundary(layer, "frontier.layer{block}.out_projection",
                                                     normalized=input_parallel, local=output_parallel)"""
        if block == 4:
            anchor += "\n                retain_prefill_projection_weight(self.weight)"
        edit("target/linear.py", anchor, anchor + f"""
                    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference

                    output_parallel = apply_gdn0_prefill_reference(layer, input_parallel, self.weight,
                                                                  output_parallel, block={block})""")
    if block in (10, 14, 18, 26, 30, 34, 38):
        downstream = block + 1
        path = "gate/radiance_grouped_observer.py"
        prior = {10: (8, 9, 10), 14: (12, 13, 14), 18: (16, 17, 18), 26: (24, 25, 26), 30: (28, 29, 30), 34: (32, 33, 34), 38: (37, 38)}[block]
        prior_names = ", ".join(f'"frontier.layer{i}."' for i in prior)
        edit(path, f'and not phase.startswith(({prior_names}))',
             f'and not phase.startswith(("frontier.layer{block}.", "frontier.layer{downstream}."))')
        if block == 10:
            edit(path, 'f"gdn{block}-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
                 """f"{'qsa' if block == 11 else 'gdn'}{block}-prefill-proj-rank-{rank}-step-{next_step:03}.pt" """.strip())
        elif block == 14:
            edit(path, "'qsa' if block == 11 else 'gdn'", "'qsa' if block in (11, 15) else 'gdn'")
        elif block == 18:
            edit(path, "'qsa' if block in (11, 15) else 'gdn'", "'qsa' if block in (11, 15, 19) else 'gdn'")
        elif block == 26:
            edit(path, "'qsa' if block in (11, 15, 19, 23) else 'gdn'",
                 "'qsa' if block in (11, 15, 19, 23, 27) else 'gdn'")
        elif block == 30:
            edit(path, "'qsa' if block in (11, 15, 19, 23, 27) else 'gdn'",
                 "'qsa' if block in (11, 15, 19, 23, 27, 31) else 'gdn'")
        elif block == 34:
            edit(path, "'qsa' if block in (11, 15, 19, 23, 27, 31) else 'gdn'",
                 "'qsa' if block in (11, 15, 19, 23, 27, 31, 35) else 'gdn'")
        else:
            edit(path, "'qsa' if block in (11, 15, 19, 23, 27, 31, 35) else 'gdn'",
                 "'qsa' if block in (11, 15, 19, 23, 27, 31, 35, 39) else 'gdn'")
        path = "target/linear.py"
        anchor = f'            observe_target_layer("qsa{downstream}.out_local", output_parallel)'
        if block not in (34, 38):
            edit(path, anchor, anchor + f"""
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight, block={downstream})
            observe_early_prefill_residual("frontier.layer{downstream}.out_projection",
                                           normalized=input_parallel, local=output_parallel)
""")
        path = "target/qsa.py"
        anchor = "        def observe_qsa(stage, value):"
        edit(path, anchor, anchor + f"""
            if ".layers.{downstream}." in self.layer_name and stage in (
                "input", "raw-qkv", "projection-input", "projection-output"
            ):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

                observe_early_prefill_residual(f"frontier.layer{downstream}.{{stage}}", value=value)
""")
    if block in (12, 16, 21, 24, 28):
        path = "gate/radiance_grouped_observer.py"
        previous = {21: (19, 20, 21), 24: (23, 24, 25), 28: (27, 28, 29)}.get(block, (block - 1, block))
        previous_names = ", ".join(f'"frontier.layer{i}."' for i in previous)
        edit(path, f'and not phase.startswith(({previous_names}))',
             f'and not phase.startswith(("frontier.layer{block}.", "frontier.layer{block + 1}.", '
             f'"frontier.layer{block + 2}."))')
        downstream_layers = {21: (22,), 24: (26,), 28: (30,)}.get(block, (block + 1, block + 2))
        last_observed_layer = {24: 25, 28: 29}.get(block, block)
        layer_suffix = ", ".join(f'".layers.{i}.linear_attn"' for i in (last_observed_layer, *downstream_layers))
        edit(path, f'".layers.{last_observed_layer}.linear_attn")):', layer_suffix + ')):')
        for downstream in downstream_layers:
            anchor = f'            observe_target_layer("gdn{downstream}.out_local", output_parallel)'
            edit("target/linear.py", anchor, anchor + f"""
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight, block={downstream})
                observe_prefill_decoder_boundary(layer, "frontier.layer{downstream}.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
    if block == 13:
        path = "target/qwen4-model.py"
        for downstream in (13, 14):
            anchor = f'            observe_target_layer("layer{downstream}.input", hidden_states)'
            edit(path, anchor, anchor + f"""
            observe_prefill_decoder_boundary(self.linear_attn, "frontier.layer{downstream}.entry",
                                             residual=hidden_states, carried=prev_block_output,
                                             injection=prev_injection)""")
    if block == 18:
        for phase, indent in (("before_ple", 16), ("after_ple", 12)):
            pad = " " * indent
            anchor = pad + f'observe_target_layer("layer19.{phase}", hidden_states)'
            edit("target/qwen4-model.py", anchor, anchor + "\n" + pad +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual"
                 + "\n" + pad + f'observe_early_prefill_residual("frontier.layer19.{phase}", value=hidden_states)')
    if block == 21:
        path = "gate/radiance_grouped_observer.py"
        edit(path, "'qsa' if block in (11, 15, 19) else 'gdn'",
             "'qsa' if block in (11, 15, 19, 23) else 'gdn'")
        anchor = '            observe_target_layer("qsa23.out_local", output_parallel)'
        edit("target/linear.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight, block=23)
            observe_early_prefill_residual("frontier.layer23.out_projection",
                                           normalized=input_parallel, local=output_parallel)
""")
    if block == 22:
        path = "target/qsa.py"
        anchor = '                observe_target_layer("qsa23." + stage, value)'
        edit(path, anchor, anchor + """
                if stage in ("input", "raw-qkv", "projection-input", "projection-output"):
                    from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

                    observe_early_prefill_residual(f"frontier.layer23.{stage}", value=value)
""")
elif sys.argv[3:] == ["--coalescing-prefill-qsa3-block4-refresh"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith("frontier.qsa3.")',
         'and phase not in ("frontier.qsa3.projection-output", "frontier.layer4.out_projection", '
         '"frontier.early.layer3.return", "frontier.layer5.entry")')
    edit(path, 'phase == "frontier.qsa3.out-local" and end - begin == 32',
         'phase == "frontier.layer4.out_projection" and end - begin == 32')
    edit(path, 'f"qsa3-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn4-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    path = "target/linear.py"
    edit(path, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference

                output_parallel = apply_gdn0_prefill_reference(layer, input_parallel, self.weight,
                                                              output_parallel, block=4)""",
         "                retain_prefill_projection_weight(self.weight)")
    edit(path, """            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight)
            observe_early_prefill_residual("frontier.qsa3.out-local",
                                           normalized=input_parallel, local=output_parallel)
""", "")
elif len(sys.argv) == 5 and sys.argv[3] in ("--coalescing-prefill-qsa3-out-apply",
                                           "--coalescing-prefill-combined-qsa7-apply",
                                           "--coalescing-prefill-combined-qsa11-apply",
                                           "--coalescing-prefill-combined-qsa15-apply",
                                           "--coalescing-prefill-combined-qsa19-apply",
                                           "--coalescing-prefill-combined-qsa23-apply",
                                           "--coalescing-prefill-combined-qsa27-apply",
                                           "--coalescing-prefill-combined-qsa31-apply",
                                           "--coalescing-prefill-combined-qsa35-apply",
                                           "--coalescing-prefill-combined-qsa39-apply"):
    block = {"--coalescing-prefill-qsa3-out-apply": 3,
             "--coalescing-prefill-combined-qsa7-apply": 7,
             "--coalescing-prefill-combined-qsa11-apply": 11,
             "--coalescing-prefill-combined-qsa15-apply": 15,
             "--coalescing-prefill-combined-qsa19-apply": 19,
             "--coalescing-prefill-combined-qsa23-apply": 23,
             "--coalescing-prefill-combined-qsa27-apply": 27,
             "--coalescing-prefill-combined-qsa31-apply": 31,
             "--coalescing-prefill-combined-qsa35-apply": 35,
             "--coalescing-prefill-combined-qsa39-apply": 39}[sys.argv[3]]
    prefix = f"prefill-qsa{block}"
    plan = Path(sys.argv[4])
    manifest = (plan / f"{prefix}-reference.json").read_bytes()
    if len(manifest) > 16384:
        raise ValueError("oversized QSA prefill manifest")
    cells = json.loads(manifest)
    payloads = {f"{prefix}-reference.manifest": manifest,
                f"{prefix}-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        raw = (plan / f"rank-{rank}.raw").read_bytes()
        if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("QSA prefill reference payload failed authentication")
        payloads[f"{prefix}-rank-{rank}.raw"] = raw
    for name, content in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(content)
        file.chmod(0o600)
        records.append(file)
    prior_block = {3: 4, 7: 6, 11: 10, 15: 14, 19: 18, 23: 22, 27: 26, 31: 30, 35: 34, 39: 38}[block]
    end = f'"prefill-gdn{prior_block}-rank-1.raw"}}:'
    edit("gate/run_resident_panels.py", end, end[:-2] + ', ' +
         ", ".join(map(json.dumps, payloads)) + '}:')
    if block == 3:
        path = "gate/radiance_grouped_observer.py"
        source = (new / path).read_text()
        begin = source.index("def apply_gdn0_prefill_reference(")
        end = source.index("\n\ndef ", begin)
        original = source[begin:end]
        edit(path, original, original.replace("*, block=0):", "*, block=0, family='gdn'):")
             .replace("prefill-gdn{block}-", "prefill-{family}{block}-"))
    phase = f"frontier.layer{block}.out_projection" if block in (11, 15, 19, 23, 27, 31, 35, 39) else f"frontier.qsa{block}.out-local"
    anchor = f"""            observe_early_prefill_residual("{phase}",
                                           normalized=input_parallel, local=output_parallel)"""
    edit("target/linear.py", anchor, anchor + f"""
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference

            layers = [module for name, module in get_forward_context().no_compile_layers.items()
                      if name.endswith(".layers.4.linear_attn")]
            if len(layers) == 1:
                output_parallel = apply_gdn0_prefill_reference(
                    layers[0], input_parallel, self.weight, output_parallel, block={block}, family="qsa",
                )""")
    if block == 11:
        path = "gate/radiance_grouped_observer.py"
        edit(path, 'and not phase.startswith(("frontier.layer10.", "frontier.layer11."))',
             'and not phase.startswith(("frontier.layer11.", "frontier.layer12."))')
        edit(path, '".layers.9.linear_attn", ".layers.10.linear_attn")):',
             '".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn")):')
        path = "target/linear.py"
        anchor = '            observe_target_layer("gdn12.out_local", output_parallel)'
        edit(path, anchor, anchor + """
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight, block=12)
                observe_prefill_decoder_boundary(layer, "frontier.layer12.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
        for phase, tensor in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                              ("mlp_input", "block_input")):
            anchor = f'            observe_target_layer("layer12.{phase}", {tensor})'
            edit("target/qwen4-model.py", anchor, anchor + f'\n            observe_prefill_decoder_boundary('
                 f'self.linear_attn, "frontier.layer12.{phase}", hidden={tensor})')
    if block == 15:
        path = "gate/radiance_grouped_observer.py"
        edit(path, 'and not phase.startswith(("frontier.layer14.", "frontier.layer15."))',
             'and not phase.startswith(("frontier.layer15.", "frontier.layer16."))')
        edit(path, '".layers.13.linear_attn", ".layers.14.linear_attn")):',
             '".layers.13.linear_attn", ".layers.14.linear_attn", ".layers.16.linear_attn")):')
        path = "target/linear.py"
        anchor = '            observe_target_layer("gdn16.out_local", output_parallel)'
        edit(path, anchor, anchor + """
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight, block=16)
                observe_prefill_decoder_boundary(layer, "frontier.layer16.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
        for phase, tensor in (("attention_result", "attn_out"), ("mlp_input", "block_input"), ("mlp_result", "mlp_out")):
            anchor = f'            observe_target_layer("layer15.{phase}", {tensor})'
            edit("target/qwen4-model.py", anchor, anchor + f'\n            observe_early_prefill_residual('
                 f'"frontier.layer15.{phase}", value={tensor})')
        anchor = '            observe_target_layer("layer15.attention_result", attn_out)'
        edit("target/qwen4-model.py", anchor,
             "            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual\n\n"
             + anchor)
    if block in (19, 23, 27):
        path = "gate/radiance_grouped_observer.py"
        previous = {19: (18, 19), 23: (21, 22, 23), 27: (26, 27)}[block]
        previous_names = ", ".join(f'"frontier.layer{i}."' for i in previous)
        edit(path, f'and not phase.startswith(({previous_names}))',
             f'and not phase.startswith(("frontier.layer{block}.", "frontier.layer{block + 1}.", '
             f'"frontier.layer{block + 2}."))')
        gdn_tail = {19: (17, 18), 23: (21, 22), 27: (25, 26)}[block]
        prior_suffix = ", ".join(f'".layers.{i}.linear_attn"' for i in gdn_tail)
        next_suffix = ", ".join(f'".layers.{i}.linear_attn"' for i in (*gdn_tail, block + 1, block + 2))
        edit(path, prior_suffix + ')):', next_suffix + ')):')
        for downstream in (block + 1, block + 2):
            anchor = f'            observe_target_layer("gdn{downstream}.out_local", output_parallel)'
            edit("target/linear.py", anchor, anchor + f"""
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight, block={downstream})
                observe_prefill_decoder_boundary(layer, "frontier.layer{downstream}.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
        if block == 19:
            anchor = '            observe_target_layer("layer19.mlp_result", mlp_out)'
            edit("target/qwen4-model.py", anchor, anchor + """
                observe_early_prefill_residual("frontier.layer19.mlp_result", value=mlp_out)
    """)
    if block == 31:
        path = "gate/radiance_grouped_observer.py"
        edit(path, 'and not phase.startswith(("frontier.layer30.", "frontier.layer31."))',
             'and not phase.startswith(("frontier.layer31.", "frontier.layer32.", "frontier.layer33."))')
        edit(path, '".layers.29.linear_attn", ".layers.30.linear_attn")):',
             '".layers.29.linear_attn", ".layers.30.linear_attn", ".layers.32.linear_attn", '
             '".layers.33.linear_attn")):')
        anchor = '                observe_target_layer(f"gdn{tail_layer}.out_local", output_parallel)'
        edit("target/linear.py", anchor, anchor + """
                if tail_layer in (32, 33):
                    from vllm.forward_context import get_forward_context
                    from vllm.v1.worker.gpu.radiance_grouped_observer import (
                        observe_prefill_decoder_boundary,
                        retain_prefill_projection_weight,
                    )

                    layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
                    if layer is not None:
                        retain_prefill_projection_weight(self.weight, block=tail_layer)
                        observe_prefill_decoder_boundary(layer, f"frontier.layer{tail_layer}.out_projection",
                                                         normalized=input_parallel, local=output_parallel)
""")
    if block == 35:
        path = "gate/radiance_grouped_observer.py"
        edit(path, 'and not phase.startswith(("frontier.layer34.", "frontier.layer35."))',
             'and not phase.startswith(("frontier.layer35.", "frontier.layer36.", "frontier.layer37."))')
        edit(path, '".layers.33.linear_attn", ".layers.34.linear_attn")):',
             '".layers.33.linear_attn", ".layers.34.linear_attn", ".layers.36.linear_attn", '
             '".layers.37.linear_attn")):')
        anchor = "\n                if tail_layer in (32, 33, 34):\n"
        edit("target/linear.py", anchor, anchor.replace("32, 33, 34", "32, 33, 34, 36, 37"))
    if block == 39:
        path = "gate/radiance_grouped_observer.py"
        anchor = "def _drain_prefill_decoder_returns(root):"
        edit(path, anchor, """_PREFILL_SCORE_FRAMES = {}


def observe_prefill_scores(batch, hidden, logits, *, sharded):
    directory = _observer_directory()
    if not directory or _PREFILL_PRODUCER_STEP < 0 or not batch.has_prefill:
        return
    root = Path(directory)
    if not ((root / "prefill-producer-only").is_file() and (root / "packet-enabled").is_file()):
        return
    import torch

    record = _PREFILL_PRODUCER_RECORDS[-1]
    starts = [int(x) for x in batch.query_start_loc_np[:len(batch.req_ids) + 1]]
    slot = record["slot"]
    offsets = batch.cu_num_logits_np[:len(batch.req_ids) + 1]
    first, last = map(int, offsets[slot:slot + 2])
    step = record["step"]
    if (sharded or step in _PREFILL_SCORE_FRAMES or starts != record["query_starts"]
            or logits.shape != (len(batch.req_ids), 248320)
            or hidden.shape != (len(batch.req_ids), 2048)
            or last - first != 1 or first != slot
            or hidden.dtype != torch.bfloat16 or logits.dtype not in (torch.bfloat16, torch.float32)
            or int(batch.logits_indices[first]) != starts[slot + 1] - 1):
        raise ValueError("unexpected focal prefill score geometry")
    _PREFILL_SCORE_FRAMES[step] = (hidden[first].detach().clone(), logits[first].detach().clone())


def _drain_prefill_scores(root):
    import torch

    if set(_PREFILL_SCORE_FRAMES) != set(_PREFILL_PRODUCER_STEPS):
        raise ValueError("prefill score capture did not cover the four frozen placements")
    rank = _prefill_capture_rank()
    with open(root / f"prefill-scores-rank-{rank}.pt", "xb", opener=_open_private_capture) as stream:
        torch.save({step: tuple(t.cpu() for t in frames)
                    for step, frames in _PREFILL_SCORE_FRAMES.items()}, stream)


""" + anchor)
        anchor = "            _drain_prefill_decoder_returns(root)"
        edit(path, anchor, anchor + "\n            _drain_prefill_scores(root)")
        path = "target/model_runner.py"
        anchor = "            logits = self.model_state.compute_sample_logits(sample_hidden_states)"
        edit(path, anchor, anchor + """

        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_prefill_scores
        observe_prefill_scores(global_input_batch, sample_hidden_states, logits,
                               sharded=shard_metadata is not None)
""".rstrip())
elif sys.argv[3:] == ["--coalescing-prefill-vocabulary-local"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "_PREFILL_SCORE_FRAMES = {}"
    edit(path, anchor, anchor + """
_PREFILL_LOCAL_SCORES = {}
_PREFILL_SCORE_WEIGHT = None
_PREFILL_SCORE_HEAD_ACTIVE = ContextVar("prefill_score_head_active", default=False)


def compute_observed_prefill_logits(compute_logits, hidden):
    directory = _observer_directory()
    if not directory or _PREFILL_PRODUCER_STEP < 0 or not (Path(directory) / "packet-enabled").is_file():
        return compute_logits(hidden)
    token = _PREFILL_SCORE_HEAD_ACTIVE.set(True)
    try:
        return compute_logits(hidden)
    finally:
        _PREFILL_SCORE_HEAD_ACTIVE.reset(token)


def observe_prefill_local_scores(hidden, logits, weight):
    global _PREFILL_SCORE_WEIGHT
    import torch

    record = _PREFILL_PRODUCER_RECORDS[-1]
    step, slot = record["step"], record["slot"]
    owners = len(record["query_starts"]) - 1
    if (step in _PREFILL_LOCAL_SCORES or hidden.shape != (owners, 2048)
            or logits.shape != (owners, 124160) or weight.shape != (124160, 2048)
            or any(t.dtype != torch.bfloat16 for t in (hidden, logits, weight))
            or not weight.is_contiguous()):
        raise ValueError("unexpected prefill vocabulary shard geometry")
    if _PREFILL_SCORE_WEIGHT is None:
        _PREFILL_SCORE_WEIGHT = weight.detach()
    elif weight.data_ptr() != _PREFILL_SCORE_WEIGHT.data_ptr():
        raise ValueError("loaded vocabulary shard changed between placements")
    _PREFILL_LOCAL_SCORES[step] = (hidden[slot].detach().clone(), logits[slot].detach().clone())
""")
    anchor = "    rank = _prefill_capture_rank()\n    with open(root / f\"prefill-scores-rank-{rank}.pt\","
    edit(path, anchor, """    rank = _prefill_capture_rank()
    if set(_PREFILL_LOCAL_SCORES) != set(_PREFILL_PRODUCER_STEPS) or _PREFILL_SCORE_WEIGHT is None:
        raise ValueError("missing rank-local prefill vocabulary evidence")
    digest = hashlib.sha256()
    for tile in _PREFILL_SCORE_WEIGHT.split(512):
        digest.update(tile.cpu().view(torch.uint8).numpy())
    with open(root / f"prefill-local-scores-rank-{rank}.pt", "xb", opener=_open_private_capture) as stream:
        torch.save(dict(weight_sha256=digest.hexdigest(), frames={
            step: tuple(t.cpu() for t in frame) for step, frame in _PREFILL_LOCAL_SCORES.items()
        }), stream)
    with open(root / f"prefill-scores-rank-{rank}.pt",""")
    anchor = "def observe_local_target_logits(hidden, logits, weight):\n    global _LM_HEAD_WEIGHT"
    edit(path, anchor, anchor + """
    if _PREFILL_SCORE_HEAD_ACTIVE.get():
        observe_prefill_local_scores(hidden, logits, weight)
""".rstrip())
    path = "target/model_runner.py"
    anchor = "            logits = self.model_state.compute_sample_logits(sample_hidden_states)"
    edit(path, anchor, """            from vllm.v1.worker.gpu.radiance_grouped_observer import compute_observed_prefill_logits
            logits = compute_observed_prefill_logits(
                self.model_state.compute_sample_logits, sample_hidden_states
            )""")
elif len(sys.argv) == 7 and sys.argv[3] == "--coalescing-prefill-vocabulary-live":
    exact_path, cpu_report_path, local_report_path = map(Path, sys.argv[4:])
    cpu_report = json.loads(cpu_report_path.read_text())
    local_report = json.loads(local_report_path.read_text())
    raw = exact_path.read_bytes()
    if len(raw) != 248320 * 2 or hashlib.sha256(raw).hexdigest() != cpu_report["output_sha256"]:
        raise ValueError("invalid vocabulary reference payload")
    payloads = {}
    for rank, descriptor in enumerate(cpu_report["checkpoint_shards"]):
        stock = local_report["ranks"][str(rank)]
        if (descriptor["rank"] != rank or descriptor["weight_sha256"] != stock["weight_sha256"]
                or not local_report["local_matches_gathered_slices"]):
            raise ValueError("runtime and checkpoint vocabulary evidence disagree")
        ref = raw[rank * 248320:(rank + 1) * 248320]
        if hashlib.sha256(ref).hexdigest() != descriptor["reference_sha256"]:
            raise ValueError("invalid rank-local vocabulary payload")
        prefix = f"prefill-vocabulary-rank-{rank}"
        manifest = json.dumps(dict(rank=rank, hidden_sha256=cpu_report["input_sha256"],
                                   weight_sha256=stock["weight_sha256"],
                                   reference_sha256=descriptor["reference_sha256"],
                                   stock={step: frame["stock_sha256"] for step, frame in stock["frames"].items()}),
                              sort_keys=True).encode()
        payloads[f"{prefix}.raw"] = ref
        payloads[f"{prefix}.manifest"] = manifest
        payloads[f"{prefix}.seal"] = hashlib.sha256(manifest).hexdigest().encode()
    for name, content in payloads.items():
        file = new / "observer/panel-1" / name
        with file.open("xb") as stream:
            stream.write(content)
        file.chmod(0o600)
        records.append(file)
    end = '"prefill-qsa39-rank-1.raw"}:'
    edit("gate/run_resident_panels.py", end, end[:-2] + ", " + ", ".join(map(json.dumps, payloads)) + "}:")
    edit("gate/successor_vocabulary_staged.py", "def project_focal(hidden, weight):\n    if (hidden.shape != (4, 2048)",
         "def project_focal(hidden, weight, *, expected_rows=4):\n    if (hidden.shape != (expected_rows, 2048)")
    path = "gate/radiance_grouped_observer.py"
    anchor = "_PREFILL_LOCAL_SCORES = {}"
    edit(path, anchor, anchor + "\n_PREFILL_VOCABULARY_RECEIPTS = {}\n_PREFILL_VOCABULARY_WEIGHT_SHA256 = None")
    anchor = '    _PREFILL_LOCAL_SCORES[step] = (hidden[slot].detach().clone(), logits[slot].detach().clone())'
    edit(path, anchor, anchor + """

    from successor_vocabulary_staged import project_focal

    rank = _prefill_capture_rank()
    root = Path(_observer_directory())
    prefix = f"prefill-vocabulary-rank-{rank}"
    raw = (root / f"{prefix}.raw").read_bytes()
    manifest = (root / f"{prefix}.manifest").read_bytes()
    if (len(manifest) > 8192 or hashlib.sha256(manifest).hexdigest() !=
            (root / f"{prefix}.seal").read_text()):
        raise ValueError("prefill vocabulary manifest authentication failed")
    gate = json.loads(manifest)

    def digest(value):
        return hashlib.sha256(value.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest()

    global _PREFILL_VOCABULARY_WEIGHT_SHA256
    if _PREFILL_VOCABULARY_WEIGHT_SHA256 is None:
        check = hashlib.sha256()
        for tile in weight.detach().split(512):
            check.update(tile.cpu().view(torch.uint8).numpy())
        _PREFILL_VOCABULARY_WEIGHT_SHA256 = check.hexdigest()
    if (gate["rank"] != rank or gate["weight_sha256"] != _PREFILL_VOCABULARY_WEIGHT_SHA256
            or len(raw) != 124160 * 2 or hashlib.sha256(raw).hexdigest() != gate["reference_sha256"]
            or digest(hidden[slot]) != gate["hidden_sha256"]
            or digest(logits[slot]) != gate["stock"][str(step)]):
        raise ValueError("live prefill vocabulary witness disagrees with its sealed operands")
    candidate, metrics = project_focal(hidden[slot:slot + 1], weight, expected_rows=1)
    actual = digest(candidate)
    if actual != gate["reference_sha256"]:
        raise ValueError("live prefill vocabulary output disagrees with independent reference")
    effective = logits.clone()
    effective[slot:slot + 1].copy_(candidate)
    if (not torch.equal(effective[:slot].view(torch.int16), logits[:slot].view(torch.int16))
            or not torch.equal(effective[slot + 1:].view(torch.int16), logits[slot + 1:].view(torch.int16))):
        raise ValueError("live vocabulary projection changed a peer")
    _PREFILL_VOCABULARY_RECEIPTS[step] = dict(
        rank=rank, step=step, slot=slot, owners=owners, peers_exact=True,
        weight_sha256=_PREFILL_VOCABULARY_WEIGHT_SHA256, input_sha256=gate["hidden_sha256"],
        stock_sha256=gate["stock"][str(step)], effective_sha256=actual, metrics=metrics,
    )
    return effective
""")
    edit(path, "        observe_prefill_local_scores(hidden, logits, weight)",
         "        return observe_prefill_local_scores(hidden, logits, weight)")
    anchor = '    with open(root / f"prefill-scores-rank-{rank}.pt",'
    edit(path, anchor, """    if set(_PREFILL_VOCABULARY_RECEIPTS) != set(_PREFILL_PRODUCER_STEPS):
        raise ValueError("missing live vocabulary projection receipts")
    with (root / f"prefill-vocabulary-causal-rank-{rank}.json").open("x") as stream:
        json.dump(_PREFILL_VOCABULARY_RECEIPTS, stream)
""" + anchor)
elif sys.argv[3:] == ["--independent-stock-prefill-census"]:
    keep = ("packet-prepare", "target-positional-wire", "prefill-producer-only", "prefill-decoder-census")
    observer = new / "observer/panel-1"
    for file in tuple(observer.iterdir()):
        if file.name not in keep:
            records.remove(file)
            file.unlink()
    if {file.name for file in observer.iterdir()} != set(keep):
        raise ValueError("independent stock observer allowlist does not match")
    path = "gate/run_resident_panels.py"
    source = (new / path).read_text()
    guards = [line for line in source.splitlines() if line.startswith(
        "    if holdout and {path.name for path in observer.iterdir()} !=")]
    if len(guards) != 1:
        raise ValueError("expected one stock observer allowlist")
    edit(path, guards[0], "    if holdout and {path.name for path in observer.iterdir()} != {"
         + ", ".join(map(json.dumps, keep)) + "}:")
    edit(path, '"csharp-checked", "csharp-coalesce"] if holdout else [])',
         '"csharp-checked", "python-arithmetic"] if holdout else [])')
    edit(path, 'f"gdn2-prefill-writer-rank-{rank}.json" if',
         'f"prefill-decoder-census-rank-{rank}.json" if')
    path = "gate/check_qwen4_packaged_answer_holdouts.py"
    anchor = '    "csharp-coalesce": ('
    edit(path, anchor, '    "python-arithmetic": ("Evaluate Python code. x = 5; y = 3; print(x * y + 4)", "19"),\n'
         + anchor)
elif sys.argv[3:] == ["--orthogonal-stock-prefill-census"]:
    path = "gate/check_qwen4_packaged_answer_holdouts.py"
    edit(path, "In C#, what exception does checked((byte)x) throw when int x = 256?",
         "What does C# throw when checked((byte)x) converts the integer x = 256 to a byte?")
    path = "gate/radiance_grouped_observer.py"
    edit(path, "if lengths != [31]:", "if lengths != [34]:")
    edit(path, "else [31, 32])", "else [32, 34])")
elif sys.argv[3:] in (["--independent-stock-prefill-block0"], ["--orthogonal-stock-prefill-block0"]):
    marker = new / "observer/panel-1/target-gdn1-prefill-writer"
    marker.touch(exist_ok=False)
    records.append(marker)
    edit("gate/run_resident_panels.py", '"prefill-decoder-census"}:',
         '"prefill-decoder-census", "target-gdn1-prefill-writer"}:')
    path = "gate/radiance_grouped_observer.py"
    begin = '    if phase in ("layer0.projection", "layer0.kernel", "layer0.recurrent", "layer0.out_projection",'
    source = (new / path).read_text()
    start = source.index(begin)
    stop = source.index("\n\n    global _GDN1_PREFILL_OPERAND_BYTES", start)
    edit(path, source[start:stop], '''    if not layer.prefix.endswith(".layers.0.linear_attn") or not phase.startswith(
        ("layer0.", "frontier.layer0.")
    ):
        return''')
    edit(path, '    focal_only = (phase.startswith("layer2.") and layer.prefix.endswith(".layers.2.linear_attn"))\n'
               '    focal_only = focal_only or phase.startswith("frontier.")',
         '    focal_only = True')
    edit(path, 'block = int(phase.split(".")[1].removeprefix("layer"))',
         'block = int(phase.split(".")[-2].removeprefix("layer"))')
    if sys.argv[3] == "--orthogonal-stock-prefill-block0":
        source = (new / path).read_text()
        start = source.index("def observe_prefill_decoder_boundary(")
        stop = source.index("\n_GDN0_PREFILL_WEIGHT", start)
        original = source[start:stop]
        guard = "    if not 0 < tokens <= 64:\n        return"
        if original.count(guard) != 2:
            raise ValueError("unexpected prefill trace token guards")
        edit(path, original, original.replace(guard, "    if tokens not in (32, 66):\n        return"))
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "            # Init cache\n            scatter_states(ssm_state, last_recurrent_state, prefill_state_indices)"
    edit(path, anchor, """            if self.prefix.endswith(".layers.0.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="layer0.recurrent", output=core_attn_out_non_spec,
                )
""" + anchor)
    path = "target/linear.py"
    anchor = '                observe_prefill_decoder_boundary(layer, "layer0.out_projection",'
    edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import retain_prefill_projection_weight

                retain_prefill_projection_weight(self.weight, block=0)
""" + anchor)
elif sys.argv[3:] == ["--independent-prefill-block1-trace"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    if not layer.prefix.endswith(".layers.0.linear_attn") or not phase.startswith(\n'
               '        ("layer0.", "frontier.layer0.")\n'
               '    ):\n        return',
         '    if not layer.prefix.endswith(".layers.1.linear_attn") or not (phase in ("projection", "kernel")\n'
         '            or phase.startswith("frontier.layer1.")):\n        return')
    path = "target/linear.py"
    anchor = '                observe_prefill_decoder_boundary(layer, "frontier.layer1.out_projection",'
    edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import retain_prefill_projection_weight

                retain_prefill_projection_weight(self.weight, block=1)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--independent-prefill-block1-apply":
    plan = Path(sys.argv[4])
    prefix = "prefill-gdn1"
    payload = (plan / f"{prefix}-reference.json").read_bytes()
    if len(payload) > 16384:
        raise ValueError("oversized independent Block 1 manifest")
    attestations = json.loads(payload)
    files = {f"{prefix}-reference.manifest": payload,
             f"{prefix}-reference.seal": hashlib.sha256(payload).hexdigest().encode()}
    for rank in (0, 1):
        raw = (plan / f"rank-{rank}.raw").read_bytes()
        if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != attestations[str(rank)]["exact_sha256"]:
            raise ValueError("independent Block 1 payload authentication failed")
        files[f"{prefix}-rank-{rank}.raw"] = raw
    for name, content in files.items():
        file = new / "observer/panel-1" / name
        with file.open("xb") as stream:
            stream.write(content)
        file.chmod(0o600)
        records.append(file)
    end = '"prefill-gdn0-rank-1.raw"}:'
    edit("gate/run_resident_panels.py", end, end[:-2] + ", " + ", ".join(map(json.dumps, files)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    if not layer.prefix.endswith(".layers.1.linear_attn") or not (phase in ("projection", "kernel")\n'
               '            or phase.startswith("frontier.layer1.")):\n        return',
         '    if not layer.prefix.endswith(".layers.2.linear_attn") or not phase.startswith(\n'
         '        ("layer2.", "frontier.layer2.")\n'
         '    ):\n        return')
    anchor = '                observe_prefill_decoder_boundary(layer, "frontier.layer2.out_projection",'
    edit("target/linear.py", anchor, """                retain_prefill_projection_weight(self.weight, block=2)
""" + anchor)
elif len(sys.argv) == 6 and sys.argv[3] == "--orthogonal-prefill-block1-block2-transfer":
    payloads = {}
    for block, argument in ((1, 4), (2, 5)):
        plan = Path(sys.argv[argument])
        prefix = f"prefill-gdn{block}"
        manifest = (plan / f"{prefix}-reference.json").read_bytes()
        if len(manifest) > 16384:
            raise ValueError("oversized transfer manifest")
        verified = json.loads(manifest)
        payloads[f"{prefix}-reference.manifest"] = manifest
        payloads[f"{prefix}-reference.seal"] = hashlib.sha256(manifest).hexdigest().encode()
        for rank in (0, 1):
            raw = (plan / f"rank-{rank}.raw").read_bytes()
            if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != verified[str(rank)]["exact_sha256"]:
                raise ValueError("transferred projection payload authentication failed")
            payloads[f"{prefix}-rank-{rank}.raw"] = raw
    for name, content in payloads.items():
        file = new / "observer/panel-1" / name
        with file.open("xb") as stream:
            stream.write(content)
        file.chmod(0o600)
        records.append(file)
    end = '"prefill-gdn0-rank-1.raw"}:'
    edit("gate/run_resident_panels.py", end, end[:-2] + ", " + ", ".join(map(json.dumps, payloads)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    anchor = '    step, rank = observation_step(), layer.tp_rank\n    payload = (root / f"prefill-{family}{block}-reference.manifest").read_bytes()'
    edit(path, anchor, """    step, rank = observation_step(), layer.tp_rank
    schedule = _PREFILL_PRODUCER_RECORDS[-1]
    expected = [0, 32] if step in (3, 21) else [0, 32, 66]
    if (step != schedule["step"] or schedule["slot"] != 0 or schedule["query_starts"] != expected
            or metadata.prefill_query_start_loc.tolist() != expected or start != 0 or end != 32):
        raise ValueError("orthogonal projection replay lost its exact focal placement")
    payload = (root / f"prefill-{family}{block}-reference.manifest").read_bytes()""")
elif sys.argv[3:] == ["--orthogonal-prefill-qsa3-trace"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    if not layer.prefix.endswith(".layers.0.linear_attn") or not phase.startswith(\n'
               '        ("layer0.", "frontier.layer0.")\n'
               '    ):\n        return',
         '    if not layer.prefix.endswith(".layers.4.linear_attn") or not phase.startswith("frontier.layer3."):\n'
         '        return')
    path = "target/qsa.py"
    anchor = "        def observe_qsa(stage, value):"
    edit(path, anchor, anchor + """
            if ".layers.3." in self.layer_name and stage in (
                "input", "raw-qkv", "projection-input", "projection-output"
            ):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

                observe_early_prefill_residual(f"frontier.layer3.{stage}", value=value)
""".rstrip())
    path = "target/linear.py"
    anchor = '            observe_target_layer("qsa.out_local", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight, block=3)
            observe_early_prefill_residual("frontier.layer3.out_projection",
                                           normalized=input_parallel, local=output_parallel)
""".rstrip())
    path = "gate/radiance_grouped_observer.py"
    edit(path, "'qsa' if block in (11, 15, 19, 23, 27, 31, 35, 39) else 'gdn'",
         "'qsa' if block in (3, 11, 15, 19, 23, 27, 31, 35, 39) else 'gdn'")
elif len(sys.argv) == 5 and sys.argv[3] == "--orthogonal-prefill-qsa3-apply":
    plan = Path(sys.argv[4])
    prefix = "prefill-qsa3"
    manifest = (plan / f"{prefix}-reference.json").read_bytes()
    if len(manifest) > 16384:
        raise ValueError("oversized alternate QSA manifest")
    cells = json.loads(manifest)
    payloads = {f"{prefix}-reference.manifest": manifest,
                f"{prefix}-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        raw = (plan / f"rank-{rank}.raw").read_bytes()
        if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("alternate QSA projection payload authentication failed")
        payloads[f"{prefix}-rank-{rank}.raw"] = raw
    for name, content in payloads.items():
        file = new / "observer/panel-1" / name
        with file.open("xb") as stream:
            stream.write(content)
        file.chmod(0o600)
        records.append(file)
    end = '"prefill-gdn2-rank-1.raw"}:'
    edit("gate/run_resident_panels.py", end, end[:-2] + ", " + ", ".join(map(json.dumps, payloads)) + "}:")
elif sys.argv[3:] == ["--orthogonal-prefill-gdn456-trace"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    if not layer.prefix.endswith(".layers.4.linear_attn") or not phase.startswith("frontier.layer3."):',
         '    if (not layer.prefix.endswith((".layers.4.linear_attn", ".layers.5.linear_attn", ".layers.6.linear_attn"))\n'
         '            or not phase.startswith(("frontier.layer4.", "frontier.layer5.", "frontier.layer6."))):')
    for block in (4, 5, 6):
        anchor = f'                observe_prefill_decoder_boundary(layer, "frontier.layer{block}.out_projection",'
        edit("target/linear.py", anchor, f"""                from vllm.v1.worker.gpu.radiance_grouped_observer import retain_prefill_projection_weight

                retain_prefill_projection_weight(self.weight, block={block})
""" + anchor)
elif len(sys.argv) == 6 and sys.argv[3] == "--orthogonal-prefill-gdn-window-apply":
    block, plan = int(sys.argv[4]), Path(sys.argv[5])
    if block not in (4, 5, 6):
        raise ValueError("only the authenticated Blocks 4–6 window is admitted")
    prefix = f"prefill-gdn{block}"
    manifest = (plan / f"{prefix}-reference.json").read_bytes()
    if len(manifest) > 16384:
        raise ValueError("oversized alternate GDN manifest")
    cells = json.loads(manifest)
    payloads = {f"{prefix}-reference.manifest": manifest,
                f"{prefix}-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        raw = (plan / f"rank-{rank}.raw").read_bytes()
        if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("alternate GDN projection payload authentication failed")
        payloads[f"{prefix}-rank-{rank}.raw"] = raw
    for name, content in payloads.items():
        file = new / "observer/panel-1" / name
        with file.open("xb") as stream:
            stream.write(content)
        file.chmod(0o600)
        records.append(file)
    end = f'"prefill-{"qsa3" if block == 4 else f"gdn{block - 1}"}-rank-1.raw"}}:'
    edit("gate/run_resident_panels.py", end, end[:-2] + ", " + ", ".join(map(json.dumps, payloads)) + "}:")
elif len(sys.argv) == 7 and sys.argv[3] in ("--orthogonal-prefill-projection-window",
                                           "--orthogonal-prefill-decoder-replay",
                                           "--independent-prefill-early-projection-window",
                                           "--independent-prefill-decoder-window"):
    first_block, last_block = {
        "--orthogonal-prefill-projection-window": (7, 11),
        "--orthogonal-prefill-decoder-replay": (7, 39),
        "--independent-prefill-early-projection-window": (1, 6),
        "--independent-prefill-decoder-window": (1, 39),
    }[sys.argv[3]]
    # Existing certified prefix projections run before this live window.
    donor, admission, module = map(Path, sys.argv[4:])
    admissions = [json.loads((admission / f"prefill-producer-rank-{rank}.json").read_text()) for rank in (0, 1)]
    if admissions[0] != admissions[1] or [record["step"] for record in admissions[0]] != [3, 6, 12, 21]:
        raise ValueError("window focal admission is not repeatable across ranks")
    identities = {row["input_hmac"] for row in admissions[0]}
    if len(identities) != 1 or any(row["slot"] != 0 or row["positions"] != list(range(32))
                                 or row["query_starts"] != ([0, 32] if row["step"] in (3, 21) else [0, 32, 66])
                                 for row in admissions[0]):
        raise ValueError("window historical paired placement changed")
    window = {"focal_hmac": identities.pop(), "blocks": {}}
    if first_block == 1:
        window["retain_input_mismatch"] = True
    late_weights = {}
    if first_block == 1 and last_block == 39:
        raw = (donor / "prefill-window.manifest").read_bytes()
        if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != (donor / "prefill-window.seal").read_text():
            raise ValueError("invalid historical late-window weight attestation")
        late_weights = json.loads(raw)["blocks"]
        if set(late_weights) != {str(block) for block in range(7, 40)}:
            raise ValueError("late-window weight inventory is incomplete")
    for block in range(first_block, last_block + 1):
        family = "qsa" if block % 4 == 3 else "gdn"
        if str(block) in late_weights:
            cell = late_weights[str(block)]
            if cell["family"] != family or set(cell["weight_sha256"]) != {"0", "1"}:
                raise ValueError(f"invalid late-window weight descriptor at Block {block}")
            window["blocks"][str(block)] = cell
            continue
        name = f"prefill-{family}{block}-reference"
        raw = (donor / f"{name}.manifest").read_bytes()
        if len(raw) > 16384 or hashlib.sha256(raw).hexdigest() != (donor / f"{name}.seal").read_text():
            raise ValueError(f"invalid historical weight attestation for Block {block}")
        weights = json.loads(raw)
        window["blocks"][str(block)] = dict(family=family,
                                          weight_sha256={str(rank): weights[str(rank)]["weight_sha256"]
                                                         for rank in (0, 1)})
    encoded = json.dumps(window, sort_keys=True).encode()
    if len(encoded) > 8192:
        raise ValueError("projection window exceeds the manifest byte budget")
    observer = new / "observer/panel-1"
    for name, content in (("prefill-window.manifest", encoded),
                          ("prefill-window.seal", hashlib.sha256(encoded).hexdigest().encode())):
        file = observer / name
        with file.open("xb") as stream:
            stream.write(content)
        file.chmod(0o600)
        records.append(file)
    file = new / "gate/prefill_projection_window_candidate.py"
    with file.open("xb") as stream:
        stream.write(module.read_bytes())
    records.append(file)
    end = f'"prefill-gdn{first_block - 1}-rank-1.raw"}}:'
    edit("gate/run_resident_panels.py", end, end[:-2] + ', "prefill-window.manifest", "prefill-window.seal"}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = '    if (not (root / "packet-enabled").is_file()\n            or not (root / f"prefill-{family}{block}-reference.seal").is_file()):\n        return output'
    edit(path, anchor, """    if not (root / "packet-enabled").is_file():
        return output
    if (WINDOW_FIRST_BLOCK <= block <= WINDOW_LAST_BLOCK and (root / "prefill-window.seal").is_file()
            and _PREFILL_PRODUCER_STEP in (3, 6, 12, 21)):
        from prefill_projection_window_candidate import apply_window

        mapping = get_forward_context().attn_metadata
        metadata = mapping.get(layer.prefix) if isinstance(mapping, dict) else None
        if (metadata is None or metadata.num_prefills == 0 or metadata.num_decodes
                or metadata.num_spec_decodes or metadata.spec_sequence_masks is not None):
            raise ValueError("prefill window requires native fresh prefill metadata")
        return apply_window(root, layer, block, family, inputs, weight, output, metadata,
                            _PREFILL_PRODUCER_RECORDS[-1], compute_prefill_gdn_output)
    if not (root / f"prefill-{family}{block}-reference.seal").is_file():
        return output""".replace("WINDOW_FIRST_BLOCK", str(first_block)).replace("WINDOW_LAST_BLOCK", str(last_block)))
    anchor = ' -v "$context/../gate/bf16_experimental_backend.py:/usr/local/lib/python3.14/dist-packages/bf16_experimental_backend.py:ro"'
    edit("target/launch.sh", anchor,
         ' -v "$context/../gate/prefill_projection_window_candidate.py:/usr/local/lib/python3.14/dist-packages/prefill_projection_window_candidate.py:ro" '
         + chr(92) + "\n" + anchor)
elif sys.argv[3:] == ["--orthogonal-prefill-final-mixer-trace"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    if (not layer.prefix.endswith((".layers.4.linear_attn", ".layers.5.linear_attn", ".layers.6.linear_attn"))\n'
               '            or not phase.startswith(("frontier.layer4.", "frontier.layer5.", "frontier.layer6."))):',
         '    if not layer.prefix.endswith(".layers.4.linear_attn") or not phase.startswith("frontier.final."):')
    path = "target/qwen4-model.py"
    anchor = "        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix("
    edit(path, anchor, """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

        observe_early_prefill_residual("frontier.final.entry", residual=hidden_states,
                                       block=block_output, injection=injection)
""" + anchor)
    anchor = '            observe_target_layer("final.sample", sample_hidden_states)'
    edit(path, anchor, anchor + """
        observe_early_prefill_residual("frontier.final.exit", multistream=multi_hidden, sample=sample_hidden_states)
""".rstrip())
    path = "target/hyperconnection.py"
    source = (new / path).read_text()
    start = source.index("    def combine_and_mix(")
    original = source[start:]
    updated = original
    updates = {
        "        trace_successor_mlp = successor_mlp_layer is not None": """        trace_successor_mlp = successor_mlp_layer is not None
        trace_prefill_final = self.input_mix_weight_up.prefix.endswith(".hyper_connection_mixer.input_mix_weight_up")
        if trace_prefill_final:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual""",
        "        if self.use_combine:\n            # produce injection logits for combine": """        if trace_prefill_final:
            observe_early_prefill_residual("frontier.final.combine_norm", multistream=hidden_states, normalized=xn)
        if self.use_combine:
            # produce injection logits for combine""",
        "        lowrank = hc_silu(lowrank, self.hc_count)": """        if trace_prefill_final:
            observe_early_prefill_residual("frontier.final.down", lowrank=lowrank)
        lowrank = hc_silu(lowrank, self.hc_count)
        if trace_prefill_final:
            observe_early_prefill_residual("frontier.final.silu", lowrank=lowrank)""",
        "            gate = self.input_mix_weight_up(lowrank)  # [M, D]": """            gate = self.input_mix_weight_up(lowrank)  # [M, D]
        if trace_prefill_final:
            observe_early_prefill_residual("frontier.final.up", gate=gate)""",
    }
    for anchor, replacement in updates.items():
        if updated.count(anchor) != 1:
            raise ValueError(f"unexpected final mixer trace anchor {anchor}")
        updated = updated.replace(anchor, replacement)
    edit(path, original, updated)
elif sys.argv[3:] == ["--orthogonal-prefill-final-mixer-operands"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_early_prefill_residual(phase, **operands):"
    edit(path, anchor, '''_FINAL_MIXER_DOWN_WEIGHT = None


def observe_final_mixer_down(weight, normalized, lowrank):
    global _FINAL_MIXER_DOWN_WEIGHT
    _FINAL_MIXER_DOWN_WEIGHT = weight
    observe_early_prefill_residual("frontier.final.down", normalized=normalized, lowrank=lowrank)


''' + anchor)
    anchor = '            if states is not None:\n                state = states[index].cpu().contiguous().view(torch.uint8).numpy()'
    edit(path, anchor, '''            if phase == "frontier.final.down" and end - begin == 32 and next_step in (3, 6, 12, 21):
                weight = _FINAL_MIXER_DOWN_WEIGHT
                if weight is None or weight.numel() * weight.element_size() > 16 * 1024**2:
                    raise ValueError("unexpected final mixer weight span")
                payload = {name: value[begin:end].cpu().contiguous() for name, value in operands.items()}
                payload["weight_sha256"] = hashlib.sha256(weight.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                with open(root / f"final-mixer-down-rank-{rank}-step-{next_step:03}.pt",
                          "xb", opener=_open_private_capture) as stream:
                    torch.save(payload, stream)
''' + anchor)
    path = "target/hyperconnection.py"
    anchor = '            observe_early_prefill_residual("frontier.final.down", lowrank=lowrank)'
    edit(path, anchor, '''            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_final_mixer_down

            observe_final_mixer_down(self.input_mix_weight_down.weight, xn, lowrank)''')
elif len(sys.argv) == 6 and sys.argv[3] == "--orthogonal-prefill-final-mixer-apply":
    plan = json.loads(Path(sys.argv[4]).read_text())
    observer = new / "observer/panel-1"
    window = json.loads((observer / "prefill-window.manifest").read_bytes())
    raw = json.dumps(dict(focal_hmac=window["focal_hmac"],
                          independent_arithmetic=plan["independent_arithmetic"]), sort_keys=True).encode()
    for name, payload in (("final-down.manifest", raw),
                          ("final-down.seal", hashlib.sha256(raw).hexdigest().encode())):
        item = observer / name
        item.write_bytes(payload)
        records.append(item)
    module = new / "gate/prefill_projection_window_candidate.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/run_resident_panels.py"
    edit(path, '"prefill-window.manifest", "prefill-window.seal"}',
         '"prefill-window.manifest", "prefill-window.seal", "final-down.manifest", "final-down.seal"}')
    path = "gate/radiance_grouped_observer.py"
    anchor = 'def observe_final_mixer_down(weight, normalized, lowrank):'
    edit(path, anchor, '''def replay_final_mixer_down(weight, normalized, lowrank):
    directory = _observer_directory()
    if not directory or _PREFILL_PRODUCER_STEP not in (3, 6, 12, 21):
        return lowrank
    root = Path(directory)
    if not (root / "packet-enabled").is_file():
        return lowrank
    from prefill_projection_window_candidate import apply_final_down

    return apply_final_down(root, _PREFILL_PRODUCER_RECORDS[-1], _prefill_capture_rank(),
                            normalized, weight, lowrank)


''' + anchor)
    path = "target/hyperconnection.py"
    anchor = '            observe_final_mixer_down(self.input_mix_weight_down.weight, xn, lowrank)'
    edit(path, anchor, anchor + '''
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_final_mixer_down

            lowrank = replay_final_mixer_down(self.input_mix_weight_down.weight, xn, lowrank)
            observe_early_prefill_residual("frontier.final.down_effective", lowrank=lowrank)''')
elif len(sys.argv) == 6 and sys.argv[3] in ("--orthogonal-prefill-final-head-apply",
                                           "--independent-prefill-final-head-apply",
                                           "--independent-prefill-final-head-bracket"):
    plan = json.loads(Path(sys.argv[4]).read_text())
    observer = new / "observer/panel-1"
    window = json.loads((observer / "prefill-window.manifest").read_bytes())
    settings = dict(focal_hmac=window["focal_hmac"], hidden_sha256=plan["hidden_sha256"], ranks=plan["ranks"])
    if sys.argv[3] == "--independent-prefill-final-head-bracket":
        settings["bracket_weight_guard"] = True
    raw = json.dumps(settings, sort_keys=True).encode()
    for name, payload in (("final-head.manifest", raw),
                          ("final-head.seal", hashlib.sha256(raw).hexdigest().encode())):
        item = observer / name
        item.write_bytes(payload)
        records.append(item)
    module = new / "gate/prefill_projection_window_candidate.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/successor_vocabulary_staged.py"
    edit(path, "hidden.shape != (4, 2048)", "hidden.shape not in ((1, 2048), (4, 2048))")
    path = "gate/run_resident_panels.py"
    end = ('"prefill-window.manifest", "prefill-window.seal"}' if sys.argv[3].startswith("--independent-prefill-final-head-")
           else '"final-down.manifest", "final-down.seal"}')
    edit(path, end, end[:-1] + ', "final-head.manifest", "final-head.seal"}')
    path = "gate/radiance_grouped_observer.py"
    anchor = 'def observe_local_target_logits(hidden, logits, weight):'
    edit(path, anchor, '''def replay_final_prefill_head(weight, hidden, logits):
    directory = _observer_directory()
    if not directory or _PREFILL_PRODUCER_STEP not in (3, 6, 12, 21):
        return logits
    root = Path(directory)
    if not (root / "packet-enabled").is_file():
        return logits
    from prefill_projection_window_candidate import apply_final_head

    return apply_final_head(root, _PREFILL_PRODUCER_RECORDS[-1], _prefill_capture_rank(),
                            hidden, weight, logits)


''' + anchor)
    path = "target/logits_processor.py"
    anchor = '        logits = observe_local_target_logits(hidden_states, logits, lm_head.weight)'
    edit(path, 'import observe_local_target_logits',
         'import observe_local_target_logits, replay_final_prefill_head')
    edit(path, anchor, anchor + '\n        logits = replay_final_prefill_head(lm_head.weight, hidden_states, logits)')
elif sys.argv[3:] in (["--next-wire-rocblas-control"], ["--next-wire-kernel-guard"]):
    rocblas_control = sys.argv[3] == "--next-wire-rocblas-control"
    if rocblas_control:
        path = "target/launch.sh"
        anchor = " -e VLLM_ROCM_USE_AITER=1 "
        edit(path, anchor, anchor + "-e TORCH_BLAS_PREFER_HIPBLASLT=0 -e ROCBLAS_USE_HIPBLASLT=0 ")
    path = "run.sh"
    anchor = "test \"$(sudo -n docker inspect -f '{{.Image}} {{.State.Running}}' \"$old\")\" = "
    template = (new / path).read_text()
    old_line, = (line for line in template.splitlines() if line.startswith(anchor))
    image, running = old_line.partition(" = ")[2].strip("'").split()
    if running != "true":
        raise ValueError("unexpected frozen control state")
    edit(path, old_line, f'''test "$(sudo -n docker inspect -f '{{{{.Image}}}}' "$old")" = '{image}'
old_running=$(sudo -n docker inspect -f '{{{{.State.Running}}}}' "$old")
kernel_since=$(date -u +'%%Y-%%m-%%d %%H:%%M:%%S UTC')
kernel_clean() {{
  local messages
  messages=$(sudo -n journalctl -k -b 0 --since "$kernel_since" --no-pager) || return 1
  ! grep -Ei 'amdgpu.*(failed to respond to msg|GPU reset begin|ring.*timeout|GPU fault)|Failed to (quiesce|resume) KFD|oom-kill' <<<"$messages"
}}
'''.replace("%%", "%").rstrip())
    anchor = '''curl -fsS --max-time 4 http://127.0.0.1:18746/health >/dev/null
curl -fsS --max-time 4 http://127.0.0.1:18746/metrics | awk '/^vllm:num_requests_(running|waiting)([{ ]|$)/ {n++; if ($NF+0!=0) busy=1} END {exit !(n>=2 && !busy)}' '''
    anchor = anchor.rstrip()
    edit(path, anchor, 'if [[ "$old_running" == true ]]; then\n' + anchor +
         '\nelse\n  test -z "$(ss -Hln sport = :18746)"\nfi')
    edit(path, 'sudo -n docker stop --timeout 40 "$old"',
         'if [[ "$old_running" == true ]]; then sudo -n docker stop --timeout 40 "$old"; fi')
    anchor = '  sudo -n docker start "$old" && CONTROL_CONTEXT_LEN'
    edit(path, anchor, '''  if ! kernel_clean; then
    printf '%s\n' 1 >"$r/exit-status.txt"
    exit 1
  fi
''' + anchor)
    anchor = 'stamp target_health_and_smoke_end'
    edit(path, anchor, anchor + '\nkernel_clean')
    if rocblas_control:
        anchor = '  bash "$dir/launch.sh" io_uring'
        edit(path, anchor, anchor + '''
  for flag in TORCH_BLAS_PREFER_HIPBLASLT ROCBLAS_USE_HIPBLASLT; do
    sudo -n docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$name" | grep -Fx "$flag=0"
  done''')
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-gdn2-causal":
    checkpoint_receipt = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    state = json.loads((observer / "next-wire-gdn2-rank-0.json").read_text())
    boundary = json.loads((observer / "next-wire-block2-rank-0.json").read_text())
    step = state["step"]
    packet = json.loads((observer / f"packet-rank-0-step-{step:03}.json").read_text())
    slot = packet["next_wire_slot"]
    start = packet["query_starts"][slot]
    if packet["positions"][start] != 56 or boundary["step"] != step:
        raise ValueError("position-56 causal stage did not start from the frozen trace")
    guard = dict(step=step, slot=slot, first=start, rows=packet["real_rows"],
                 input_sha256=boundary["boundaries"]["attention_input"],
                 stock_sha256=state["stages"]["projection"]["qkvz"],
                 weight_sha256=checkpoint_receipt["ranks"]["0"]["weight_sha256"])
    raw = json.dumps(guard, sort_keys=True).encode()
    for name, payload in (("next-wire-gdn2-causal.config", raw),
                          ("next-wire-gdn2-causal.seal", hashlib.sha256(raw).hexdigest().encode())):
        item = new / "observer/panel-3" / name
        item.write_bytes(payload)
        records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_next_wire_gdn2(layer, site, **tensors):"
    edit(path, anchor, '''def replay_next_wire_qkvz(layer, inputs, weight, stock):
    packet = _NEXT_WIRE_PACKET
    directory = _observer_directory()
    if (packet is None or not directory or not layer.prefix.endswith(".layers.2.linear_attn")
            or not (Path(directory) / "next-wire-gdn2-causal.seal").is_file()):
        return stock
    slot = packet["next_wire_slot"]
    first = packet["query_starts"][slot]
    position = int(_PACKET_ARENA[packet["step"], 1, first].item())
    from successor_gdn_staged_holdout import apply_next_wire_gdn2

    return apply_next_wire_gdn2(Path(directory), packet, position, inputs, weight, stock)


''' + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '            observe_next_wire_gdn2(self, "projection", qkvz=projected_states_qkvz, ba=projected_states_ba)'
    edit(path, anchor, anchor + '''
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_next_wire_qkvz

            projected_states_qkvz = replay_next_wire_qkvz(
                self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
            )''')
elif sys.argv[3:] == ["--trace-next-wire-gdn2"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_BLOCK2 = {}\n", "_NEXT_WIRE_BLOCK2 = {}\n_NEXT_WIRE_GDN2 = {}\n")
    edit(path, '"_NEXT_WIRE_BLOCK2", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_BLOCK2", "_NEXT_WIRE_GDN2", "_SUCCESSOR_QKVZ_FRAME"')
    anchor = "def observe_next_wire_block2(site, value):"
    edit(path, anchor, '''def observe_next_wire_gdn2(layer, site, **tensors):
    packet = _NEXT_WIRE_PACKET
    if packet is None or not layer.prefix.endswith(".layers.2.linear_attn"):
        return
    first = packet["query_starts"][packet["next_wire_slot"]]
    if site in _NEXT_WIRE_GDN2 or len(_NEXT_WIRE_GDN2) >= 6:
        raise ValueError("duplicate next-wire GDN2 stage")
    rows = packet["real_rows"]
    if any(value is None or value.shape[0] != rows or value[0].numel() > 8192
           for value in tensors.values()):
        raise ValueError("unexpected next-wire GDN2 row descriptor")
    _NEXT_WIRE_GDN2[site] = {key: value[first].detach().clone() for key, value in tensors.items()}


def observe_next_wire_gdn2_state(layer, metadata, conv, recurrent):
    packet = _NEXT_WIRE_PACKET
    if packet is None or not layer.prefix.endswith(".layers.2.linear_attn"):
        return
    import torch

    if "state" in _NEXT_WIRE_GDN2:
        raise ValueError("duplicate next-wire GDN2 state capture")
    indices, counts, starts = (metadata.spec_state_indices_tensor, metadata.num_accepted_tokens,
                                metadata.spec_query_start_loc)
    owners = len(packet["owners"])
    if (metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes != owners
            or indices is None or indices.ndim != 2 or indices.shape[0] < owners or indices.shape[1] != 4
            or counts is None or counts.numel() < owners or starts is None or starts.numel() < owners + 1):
        raise ValueError("unsupported next-wire GDN2 state metadata")
    length = layer.conv1d.weight.size(-1) - 1
    if conv.ndim != 3 or length != 3 or conv.shape[-1] < 6 or recurrent.ndim != 4:
        raise ValueError("unexpected next-wire GDN2 state layout")
    if conv[0].numel() * conv.element_size() + recurrent[0].numel() * recurrent.element_size() > 4 * 1024**2:
        raise ValueError("next-wire GDN2 state capture exceeds 4 MiB")
    slot = packet["next_wire_slot"]
    row = indices[slot:slot + 1].long()
    accepted = counts[slot:slot + 1].long().clone()
    column = (accepted - 1).clamp(0, 3)
    conv_index = row[:, 0]
    recurrent_index = row.gather(1, column[:, None]).flatten()
    selected = conv.index_select(0, conv_index.clamp(0, conv.shape[0] - 1))
    window = (column[:, None] + torch.arange(length, device=column.device)).unsqueeze(1).expand(1, selected.shape[1], length)
    _NEXT_WIRE_GDN2["state"] = dict(conv_history=selected.gather(2, window),
        recurrent=recurrent.index_select(0, recurrent_index.clamp(0, recurrent.shape[0] - 1)),
        accepted=accepted, conv_index=conv_index.clone(), recurrent_index=recurrent_index.clone(),
        starts=starts[:owners + 1].clone(), limits=(conv.shape[0], recurrent.shape[0]))


''' + anchor)
    anchor = '            json.dump(dict(rank=rank, step=packet["step"], boundaries=boundaries), stream)'
    edit(path, anchor, anchor + '''
        trace = _NEXT_WIRE_GDN2
        if set(trace) != {"projection", "state", "core_input", "post_conv", "core_output"}:
            raise ValueError(f"next-wire GDN2 trace saw {sorted(trace)} instead of the sealed native stages")
        state = trace["state"]
        conv_limit, recurrent_limit = state["limits"]
        count = int(state["accepted"].cpu().item())
        conv_index = int(state["conv_index"].cpu().item())
        recurrent_index = int(state["recurrent_index"].cpu().item())
        if (not 1 <= count <= 4 or not 0 < conv_index < conv_limit
                or not 0 < recurrent_index < recurrent_limit
                or state["starts"].cpu().tolist() != packet["query_starts"]):
            raise ValueError("next-wire GDN2 state selection failed validation")
        data = {site: {key: hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                       for key, value in tensors.items()
                       if site != "state" or key in ("conv_history", "recurrent")}
                for site, tensors in trace.items()}
        with (root / f"next-wire-gdn2-rank-{rank}.json").open("x") as stream:
            json.dump(dict(rank=rank, step=packet["step"], accepted=count,
                           conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)
''')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = '            projected_states_ba = projected_states_ba.view(num_tokens, -1)'
    edit(path, anchor, anchor + '''
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn2

            observe_next_wire_gdn2(self, "projection", qkvz=projected_states_qkvz, ba=projected_states_ba)''')
    anchor = '        use_fused_gdn_spec_decode = ('
    edit(path, anchor, '''        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn2

        observe_next_wire_gdn2(self, "projection", qkvz=mixed_qkvz, ba=ba)
''' + anchor)
    anchor = '        observe_gdn_entry(self, attn_metadata, conv_state, ssm_state)'
    edit(path, anchor, anchor + '''
        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn2, observe_next_wire_gdn2_state

        observe_next_wire_gdn2_state(self, attn_metadata, conv_state, ssm_state)''')
    anchor = '        a = a[:num_actual_tokens]\n\n        trace_pure_spec'
    edit(path, anchor, '''        a = a[:num_actual_tokens]
        observe_next_wire_gdn2(self, "core_input", qkv=mixed_qkv, a=a, b=b)

        trace_pure_spec''')
    anchor = '        if trace_pure_spec:\n            observe_target_layer(site_prefix + "conv", mixed_qkv_spec)'
    edit(path, anchor, '        observe_next_wire_gdn2(self, "post_conv", qkv=mixed_qkv_spec)\n' + anchor)
    anchor = '        elif not prefill_in_place:\n            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)'
    edit(path, anchor, anchor + '\n        observe_next_wire_gdn2(self, "core_output", recurrent=core_attn_out[:num_actual_tokens])')
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-gdn38-causal":
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    for rank in (0,):
        state = json.loads((observer / f"next-wire-gdn38-rank-{rank}.json").read_text())
        boundary = json.loads((observer / f"next-wire-block38-rank-{rank}.json").read_text())
        step = state["step"]
        packet = json.loads((observer / f"packet-rank-{rank}-step-{step:03}.json").read_text())
        slot = packet["next_wire_slot"]
        first = packet["query_starts"][slot]
        if packet["positions"][first] != 56 or boundary["step"] != step:
            raise ValueError("Block 38 replay requires the paired position-56 witness")
        guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                     input_sha256=boundary["boundaries"]["attention_input"],
                     stock_sha256=state["stages"]["projection"]["qkvz"],
                     weight_sha256=weights[str(rank)])
        raw = json.dumps(guard, sort_keys=True).encode()
        stem = f"next-wire-gdn38-causal-rank-{rank}"
        for name, payload in ((f"{stem}.config", raw),
                              (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
            item = new / "observer/panel-3" / name
            item.write_bytes(payload)
            records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    anchor = """    elif layer.prefix.endswith(".layers.20.linear_attn"):
        block, seal = 20, f'next-wire-gdn20-causal-rank-{packet["rank"]}.seal'"""
    edit(path, anchor, anchor + anchor.replace("20", "38").replace("    elif", "\n    elif", 1))
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-gdn22-causal":
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    for rank in (0, 1):
        state = json.loads((observer / f"next-wire-gdn22-rank-{rank}.json").read_text())
        boundary = json.loads((observer / f"next-wire-block22-rank-{rank}.json").read_text())
        step = state["step"]
        packet = json.loads((observer / f"packet-rank-{rank}-step-{step:03}.json").read_text())
        slot = packet["next_wire_slot"]
        first = packet["query_starts"][slot]
        if packet["positions"][first] != 56 or boundary["step"] != step:
            raise ValueError("Block 22 replay requires the paired position-56 witness")
        guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                     input_sha256=boundary["boundaries"]["attention_input"],
                     stock_sha256=state["stages"]["projection"]["qkvz"],
                     weight_sha256=weights[str(rank)])
        raw = json.dumps(guard, sort_keys=True).encode()
        stem = f"next-wire-gdn22-causal-rank-{rank}"
        for name, payload in ((f"{stem}.config", raw),
                              (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
            item = new / "observer/panel-3" / name
            item.write_bytes(payload)
            records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    anchor = """    elif layer.prefix.endswith(".layers.20.linear_attn"):
        block, seal = 20, f'next-wire-gdn20-causal-rank-{packet["rank"]}.seal'"""
    edit(path, anchor, anchor + anchor.replace("20", "22").replace("    elif", "\n    elif", 1))
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-gdn20-causal":
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    for rank in (0, 1):
        state = json.loads((observer / f"next-wire-gdn20-rank-{rank}.json").read_text())
        boundary = json.loads((observer / f"next-wire-block20-rank-{rank}.json").read_text())
        step = state["step"]
        packet = json.loads((observer / f"packet-rank-{rank}-step-{step:03}.json").read_text())
        slot = packet["next_wire_slot"]
        first = packet["query_starts"][slot]
        if packet["positions"][first] != 56 or boundary["step"] != step:
            raise ValueError("Block 20 replay requires the paired position-56 witness")
        guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                     input_sha256=boundary["boundaries"]["attention_input"],
                     stock_sha256=state["stages"]["projection"]["qkvz"],
                     weight_sha256=weights[str(rank)])
        raw = json.dumps(guard, sort_keys=True).encode()
        stem = f"next-wire-gdn20-causal-rank-{rank}"
        for name, payload in ((f"{stem}.config", raw),
                              (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
            item = new / "observer/panel-3" / name
            item.write_bytes(payload)
            records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    anchor = """    elif layer.prefix.endswith(".layers.18.linear_attn"):
        block, seal = 18, f'next-wire-gdn18-causal-rank-{packet["rank"]}.seal'"""
    edit(path, anchor, anchor + anchor.replace("18", "20").replace("    elif", "\n    elif", 1))
elif len(sys.argv) == 6 and sys.argv[3] in ("--next-wire-gdn18-causal", "--next-wire-gdn18-out-causal"):
    output_projection = sys.argv[3].endswith("-out-causal")
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    for rank in ((1,) if output_projection else (0, 1)):
        state = json.loads((observer / f"next-wire-gdn18-rank-{rank}.json").read_text())
        boundary = json.loads((observer / f"next-wire-block18-rank-{rank}.json").read_text())
        step = state["step"]
        packet = json.loads((observer / f"packet-rank-{rank}-step-{step:03}.json").read_text())
        slot = packet["next_wire_slot"]
        first = packet["query_starts"][slot]
        if packet["positions"][first] != 56 or boundary["step"] != step:
            raise ValueError("Block 18 replay requires the paired position-56 witness")
        guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                     input_sha256=boundary["boundaries"]["attention_input"],
                     stock_sha256=state["stages"]["projection"]["qkvz"],
                     weight_sha256=weights[str(rank)])
        if output_projection:
            local = state["stages"]["local_output"]
            guard.update(input_sha256=local["inputs"], stock_sha256=local["values"])
        raw = json.dumps(guard, sort_keys=True).encode()
        stem = f"next-wire-gdn18-causal{'-out' if output_projection else ''}-rank-{rank}"
        for name, payload in ((f"{stem}.config", raw),
                              (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
            item = new / "observer/panel-3" / name
            item.write_bytes(payload)
            records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    if output_projection:
        path = "gate/radiance_grouped_observer.py"
        anchor = "def observe_next_wire_gdn18(layer, site, **tensors):"
        edit(path, anchor, """def replay_next_wire_gdn18_output(inputs, weight, stock):
    packet = _NEXT_WIRE_PACKET
    directory = _observer_directory()
    if (packet is None or not directory or packet["rank"] != 1
            or not (Path(directory) / "next-wire-gdn18-causal-out-rank-1.seal").is_file()):
        return stock
    slot = packet["next_wire_slot"]
    first = packet["query_starts"][slot]
    position = int(_PACKET_ARENA[packet["step"], 1, first].item())
    from successor_gdn_staged_holdout import apply_next_wire_gdn2

    return apply_next_wire_gdn2(Path(directory), packet, position, inputs, weight, stock, block=18, kind="out")


""" + anchor)
        path = "target/linear.py"
        anchor = '            observe_next_wire_gdn18(self, "local_output", inputs=input_parallel, values=output_parallel)'
        edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_next_wire_gdn18_output

            output_parallel = replay_next_wire_gdn18_output(input_parallel, self.weight, output_parallel)""")
    else:
        path = "gate/radiance_grouped_observer.py"
        anchor = """    elif layer.prefix.endswith(".layers.14.linear_attn"):
            block, seal = 14, f'next-wire-gdn14-causal-rank-{packet["rank"]}.seal'"""
        edit(path, anchor, anchor + anchor.replace("14", "18").replace("    elif", "\n    elif", 1))
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-gdn14-causal":
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    for rank in (0, 1):
        state = json.loads((observer / f"next-wire-gdn14-rank-{rank}.json").read_text())
        boundary = json.loads((observer / f"next-wire-block14-rank-{rank}.json").read_text())
        step = state["step"]
        packet = json.loads((observer / f"packet-rank-{rank}-step-{step:03}.json").read_text())
        slot = packet["next_wire_slot"]
        first = packet["query_starts"][slot]
        if packet["positions"][first] != 56 or boundary["step"] != step:
            raise ValueError("Block 14 replay requires the paired position-56 witness")
        guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                     input_sha256=boundary["boundaries"]["attention_input"],
                     stock_sha256=state["stages"]["projection"]["qkvz"],
                     weight_sha256=weights[str(rank)])
        raw = json.dumps(guard, sort_keys=True).encode()
        stem = f"next-wire-gdn14-causal-rank-{rank}"
        for name, payload in ((f"{stem}.config", raw),
                              (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
            item = new / "observer/panel-3" / name
            item.write_bytes(payload)
            records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    edit(path, """    if (packet is None or not directory or not layer.prefix.endswith(".layers.2.linear_attn")
            or not (Path(directory) / "next-wire-gdn2-causal.seal").is_file()):
        return stock""", """    if packet is None or not directory:
        return stock
    if layer.prefix.endswith(".layers.2.linear_attn"):
        block, seal = 2, "next-wire-gdn2-causal.seal"
    elif layer.prefix.endswith(".layers.14.linear_attn"):
        block, seal = 14, f'next-wire-gdn14-causal-rank-{packet["rank"]}.seal'
    else:
        return stock
    if not (Path(directory) / seal).is_file():
        return stock""")
    edit(path, "return apply_next_wire_gdn2(Path(directory), packet, position, inputs, weight, stock)",
         "return apply_next_wire_gdn2(Path(directory), packet, position, inputs, weight, stock, block=block)")
elif sys.argv[3:] == ["--trace-next-wire-gdn14-sections"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "    _NEXT_WIRE_GDN14[site] = {key: value[first].detach().clone() for key, value in tensors.items()}"
    edit(path, anchor, anchor + """
    if site == "projection":
        packed = _NEXT_WIRE_GDN14[site]["qkvz"]
        qkv_width = (2 * layer.num_k_heads * layer.head_k_dim
                     + layer.num_v_heads * layer.head_v_dim) // layer.tp_size
        if packed.shape != (6144,) or qkv_width != 4096:
            raise ValueError("unexpected Block 14 packed section geometry")
        _NEXT_WIRE_GDN14[site]["packed_qkv"] = packed[:qkv_width]
        _NEXT_WIRE_GDN14[site]["packed_z"] = packed[qkv_width:]
""")
elif sys.argv[3:] == ["--trace-next-wire-gdn18-local-output"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'not layer.prefix.endswith(".layers.18.linear_attn"):\n        return\n    first = packet',
         'not layer.prefix.endswith((".layers.18.linear_attn", ".layers.18.linear_attn.out_proj")):\n'
         '        return\n    first = packet')
    edit(path, '"normalized", "attention_output"}', '"normalized", "attention_output", "local_output"}')
    path = "target/linear.py"
    anchor = "        if self.reduce_results and self.tp_size > 1:\n            output = tensor_model_parallel_all_reduce(output_parallel)"
    edit(path, anchor, """        if self.prefix.endswith(".layers.18.linear_attn.out_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn18

            observe_next_wire_gdn18(self, "local_output", inputs=input_parallel, values=output_parallel)
""" + anchor)
elif sys.argv[3:] == ["--trace-next-wire-gdn18-output"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "len(_NEXT_WIRE_GDN18) >= 6", "len(_NEXT_WIRE_GDN18) >= 9")
    anchor = '        trace = _NEXT_WIRE_GDN18\n        if set(trace) != {"projection", "state", "core_input", "post_conv", "core_output"}:'
    edit(path, anchor, """        trace = _NEXT_WIRE_GDN18
        common = {"projection", "state", "core_input", "post_conv", "core_output",
                  "normalized", "attention_output"}
        if set(trace) not in (common, common | {"norm_inputs"}):""")
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "        core_attn_out = self.norm(core_attn_out, z)\n        if trace_norm20:"
    edit(path, anchor, """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn18

        observe_next_wire_gdn18(self, "norm_inputs", recurrent=core_attn_out, z=z)
        core_attn_out = self.norm(core_attn_out, z)
        if trace_norm20:""")
    anchor = "        output, _ = self.out_proj(core_attn_out.flatten(-2))\n        return output\n\n    def forward_hip("
    edit(path, anchor, """        observe_next_wire_gdn18(self, "normalized", values=core_attn_out)
        output, _ = self.out_proj(core_attn_out.flatten(-2))
        observe_next_wire_gdn18(self, "attention_output", values=output)
        return output

    def forward_hip(""")
    anchor = "                output, _ = self.out_proj(core_attn_out.flatten(-2))\n                return output\n            z_out"
    edit(path, anchor, """                observe_next_wire_gdn18(self, "normalized", values=core_attn_out)
                output, _ = self.out_proj(core_attn_out.flatten(-2))
                observe_next_wire_gdn18(self, "attention_output", values=output)
                return output
            z_out""")
elif len(sys.argv) == 5 and sys.argv[3] == "--refresh-next-wire-replay-diagnostic":
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[4], module)
    compile(module.read_text(), str(module), "exec")
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-shared37-causal":
    observer = old / "observer/panel-3"
    state = json.loads((observer / "next-wire-block37-rank-0.json").read_text())
    step = state["step"]
    packet = json.loads((observer / f"packet-rank-0-step-{step:03}.json").read_text())
    slot = packet["next_wire_slot"]
    first = packet["query_starts"][slot]
    if packet["positions"][first] != 56 or state["rank"] != 0:
        raise ValueError("Block 37 shared replay requires rank 0 at position 56")
    boundary = state["boundaries"]
    guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                 input_sha256=boundary["shared_gate_up_input"],
                 stock_sha256=boundary["shared_gate_up_output"],
                 weight_sha256=json.loads(Path(sys.argv[4]).read_text())["0"])
    raw = json.dumps(guard, sort_keys=True).encode()
    stem = "next-wire-gdn37-causal-shared-rank-0"
    for name, payload in ((f"{stem}.config", raw),
                          (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
        item = new / "observer/panel-3" / name
        item.write_bytes(payload)
        records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def replay_next_wire_gdn25_output(")
    end = source.index("\ndef ", start + 1) + 1
    prior = source[start:end]
    replay = prior.replace("gdn25_output", "shared37_gate_up").replace(
        "gdn25-causal-out-rank-1", "gdn37-causal-shared-rank-0"
    ).replace('packet["rank"] != 1', 'packet["rank"] != 0').replace(
        'block=25, kind="out"', 'block=37, kind="shared"'
    )
    edit(path, prior, prior + replay)
    path = "target/qwen4-model.py"
    anchor = '                    observe_next_wire_block2(f"shared_{site}_output", result)'
    edit(path, anchor, anchor + """
                    if site == "gate_up":
                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_next_wire_shared37_gate_up

                        replayed = replay_next_wire_shared37_gate_up(inputs[0], _module.weight, result)
                        if replayed is not result:
                            return (replayed, *output[1:]) if isinstance(output, tuple) else replayed""")
elif sys.argv[3:] == ["--trace-next-wire-shared37"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "len(_NEXT_WIRE_BLOCK2) >= 13", "len(_NEXT_WIRE_BLOCK2) >= 19")
    edit(path, '"mlp_result", "moe_input", "router_logits", "routed", "shared"}',
         '"mlp_result", "moe_input", "router_logits", "routed", "shared",\n'
         '                    "shared_gate_up_input", "shared_gate_up_output",\n'
         '                    "shared_down_input", "shared_down_output",\n'
         '                    "shared_gate_input", "shared_gate_output"}')
    path = "target/qwen4-model.py"
    anchor = '        if prefix.endswith(".layers.18.mlp") and self.shared_expert is not None:'
    edit(path, anchor, """        if prefix.endswith(".layers.37.mlp") and self.shared_expert is not None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2

            def observe_shared37(site):
                def observe(_module, inputs, output):
                    result = output[0] if isinstance(output, tuple) else output
                    observe_next_wire_block2(f"shared_{site}_input", inputs[0])
                    observe_next_wire_block2(f"shared_{site}_output", result)
                return observe

            self.shared_expert.gate_up_proj.register_forward_hook(observe_shared37("gate_up"))
            self.shared_expert.down_proj.register_forward_hook(observe_shared37("down"))
            self.shared_expert.expert_gate.register_forward_hook(observe_shared37("gate"))

""" + anchor)
elif sys.argv[3:] == ["--trace-next-wire-mlp37"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "len(_NEXT_WIRE_BLOCK2) >= 8", "len(_NEXT_WIRE_BLOCK2) >= 13")
    edit(path, '"attention_result", "mlp_residual", "mlp_input", "mlp_injection"}',
         '"attention_result", "mlp_residual", "mlp_input", "mlp_injection",\n'
         '                    "mlp_result", "moe_input", "router_logits", "routed", "shared"}')
    path = "target/qwen4-model.py"
    anchor = "        return hidden_states, mlp_out, injection"
    edit(path, anchor, """        if self.layer_idx == 37:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2

            observe_next_wire_block2("mlp_result", mlp_out)
""" + anchor)
    path = "target/moe_runner.py"
    anchor = '        trace_layer9_moe = self.layer_name.endswith(".layers.9.mlp.experts")'
    edit(path, anchor, """        if self.layer_name.endswith(".layers.37.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2

            observe_next_wire_block2("moe_input", hidden_states)
            observe_next_wire_block2("router_logits", router_logits)

""" + anchor)
    anchor = '        if self.layer_name.endswith(".layers.31.mlp.experts"):'
    edit(path, anchor, """        if self.layer_name.endswith(".layers.37.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2

            observe_next_wire_block2("routed", fused_output)
            observe_next_wire_block2("shared", shared_output if shared_output is not None else fused_output[:, :0])

""" + anchor)
elif ((len(sys.argv) == 6 and sys.argv[3] == "--stock-mode-bracket")
      or (len(sys.argv) in (8, 9, 10, 11) and sys.argv[3] == "--forced-stock-mode-bracket")):
    import re

    mode, script = sys.argv[4:6]
    allowed = ("target-only", "mtp", "dflash")
    if sys.argv[3] == "--forced-stock-mode-bracket":
        allowed += ("mtp1", "mtp0")
    if mode not in allowed:
        raise ValueError("unknown stock comparison mode")
    module = new / "gate/check_qwen4_stock_modes.py"
    shutil.copyfile(script, module)
    compile(module.read_text(), str(module), "exec")
    records.append(module)
    path = "target/launch.sh"
    command = (new / path).read_text()
    flag, = re.findall(r" --speculative-config '\{[^\n]+\}'", command)
    if json.loads(flag.split("'", 2)[1])["method"] != "dflash":
        raise ValueError("expected the preserved DFlash2 comparator")
    if mode != "dflash":
        replacement = ""
        if mode != "target-only":
            config = dict(method="mtp", num_speculative_tokens=1 if mode == "mtp1" else 3)
            if mode == "mtp0":
                config["num_speculative_tokens_per_batch_size"] = [[1, 1, 0]]
            replacement = " --speculative-config '" + json.dumps(config) + "'"
        edit(path, flag, replacement)
    runner = '  timeout -k 10 720 python3 "$r/gate/run_resident_panels.py" "$r" --stock-holdout'
    if sys.argv[3] == "--forced-stock-mode-bracket":
        package, shared = map(Path, sys.argv[6:8])
        trace_pair = len(sys.argv) == 10 and sys.argv[8] in (
            "--trace-pair", "--trace-pair-block3", "--capture-pair-qkv", "--causal-pair-qkv",
            "--causal-pair-qkv-trace-block4", "--causal-pair-qkv-capture-block4", "--causal-pair-qkv-apply-block4", "--causal-pair-qkv-trace-block10", "--causal-pair-qkv-carry-block10", "--causal-pair-qkv-hc-block10", "--causal-pair-qkv-apply-hc-block10", "--causal-pair-qkv-trace-block15", "--causal-pair-qkv-out-block15", "--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19",
        )
        head_trace = trace_pair or sys.argv[8:] in (
            ["--trace-first-decode-head"], ["--trace-first-decode-operands"],
        )
        trace = head_trace or sys.argv[8:] == ["--trace-first-decode"]
        peer_capture = len(sys.argv) == 11 and sys.argv[8] == "--capture-mixed-operands"
        peer_trial = peer_capture or (len(sys.argv) == 11 and sys.argv[8] == "--prepared-exact-peer")
        prepared = peer_trial or (len(sys.argv) == 10 and sys.argv[8] in
                                  ("--prepared-exact-head", "--prepared-exact-bracket"))
        if sys.argv[8:] and not trace and not prepared and sys.argv[8:] != ["--capture-score-window"]:
            raise ValueError("unknown forced-history trace option")
        imports = new / "gate/forced-tools"
        shutil.copytree(package, imports / "qwen_r9700_lab", ignore=shutil.ignore_patterns("__pycache__"))
        records.extend(file for file in imports.rglob("*") if file.is_file())
        sys.path.insert(0, str(imports))
        from qwen_r9700_lab.qwen4_worker_overlay import build
        worker = new / "target/model_runner.py"
        worker.write_text(build(worker.read_bytes(), trace_first_decode=trace, trace_head=head_trace,
                               prepared_head=prepared))
        if prepared:
            if (peer_trial or sys.argv[8] == "--prepared-exact-bracket") and "--no-enable-prefix-caching" not in command:
                raise ValueError("matched stock brackets require the staged prefix cache to be disabled")
            reference = imports / "prepared-head-reference.json"
            shutil.copyfile(sys.argv[9], reference)
            records.append(reference)
            staged = new / "gate/successor_vocabulary_staged.py"
            shutil.copyfile(Path(script).with_name(staged.name), staged)
            compile(staged.read_text(), str(staged), "exec")
            anchor = "        logits = self._apply_head(lm_head, hidden_states, embedding_bias)\n        from vllm.v1.worker.gpu.radiance_grouped_observer"
            edit("target/logits_processor.py", anchor, """        from qwen_r9700_lab.qwen4_prepared_vocabulary import maybe_project_prepared_head

        logits = maybe_project_prepared_head(
            hidden_states, lm_head.weight, embedding_bias, head_dtype=self.head_dtype,
            quantization=type(lm_head.quant_method).__name__,
            stock_project=lambda: self._apply_head(lm_head, hidden_states, embedding_bias),
        )
        if logits is None:
            logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        from vllm.v1.worker.gpu.radiance_grouped_observer""")
        if trace:
            model = "target/qwen4-model.py"
            anchor = "        full_num_tokens = positions.shape[-1]\n"
            edit(model, anchor, """        from qwen_r9700_lab.qwen4_forced_worker import observe_first_decode

        observe_first_decode("embedding", hidden_states)
""" + anchor)
            anchor = "            if captures_decoder_exit(layer_idx):\n"
            edit(model, anchor, """            observe_first_decode(f"exit.{layer_idx:02d}", block_output)
""" + anchor)
        if trace_pair and sys.argv[8] != "--trace-pair":
            observer = "gate/radiance_grouped_observer.py"
            anchor = '    """Fingerprint focal target decoder rows after the measured waves."""\n'
            edit(observer, anchor, anchor + """    if site.startswith(("layer3.", "qsa.")):
        from qwen_r9700_lab.qwen4_forced_worker import observe_first_decode_block3

        observe_first_decode_block3(site, tensor)
""")
        if trace_pair and sys.argv[8] == "--capture-pair-qkv":
            anchor = "def capture_successor_qsa3(inputs, weight, output, *, kind):\n"
            edit(observer, anchor, anchor + """    if kind == "qkv":
        from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

        capture_first_decode_qkv(inputs, weight, output)
""")
        if trace_pair and sys.argv[8].startswith("--causal-pair-qkv"):
            if sys.argv[8].endswith(("-block4", "-block10", "-block15", "-block17", "-block16", "-block19")):
                anchor = '        observe_first_decode_block3(site, tensor)\n'
                edit(observer, anchor, anchor + """    if site.startswith(("layer4.", "gdn4.", "layer10.", "gdn10.", "successor.layer10.", "carry.", "layer15.", "qsa15.", "layer17.", "gdn17.", "layer16.", "gdn16.", "block16gdn.", "successor.layer16.", "layer19.", "qsa19.")):
        from qwen_r9700_lab.qwen4_forced_worker import observe_first_decode_gdn

        observe_first_decode_gdn(site, tensor)
""")
            if sys.argv[8] == "--causal-pair-qkv-capture-block4":
                anchor = '                observe_target_layer("gdn4.qkvz_raw", projected_states_qkvz)\n'
                edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

                capture_first_decode_qkv(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, output_width=6144,
                )
""")
            if sys.argv[8] in ("--causal-pair-qkv-apply-block4", "--causal-pair-qkv-trace-block10",
                                "--causal-pair-qkv-carry-block10", "--causal-pair-qkv-hc-block10",
                                "--causal-pair-qkv-apply-hc-block10", "--causal-pair-qkv-trace-block15", "--causal-pair-qkv-out-block15", "--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                anchor = '                observe_target_layer("gdn4.qkvz_replayed", projected_states_qkvz)\n'
                edit("target/qwen_gdn_linear_attn.py", anchor, """                from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_gdn4

                projected_states_qkvz = intervene_first_decode_gdn4(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                )
""" + anchor)
            if sys.argv[8] == "--causal-pair-qkv-trace-block10":
                anchor = '                observe_target_layer("successor.layer10.qkvz_raw", projected_states_qkvz)\n'
                edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

                capture_first_decode_qkv(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, output_width=6144,
                )
""")
            if sys.argv[8] in ("--causal-pair-qkv-carry-block10", "--causal-pair-qkv-hc-block10",
                                "--causal-pair-qkv-apply-hc-block10", "--causal-pair-qkv-trace-block15", "--causal-pair-qkv-out-block15", "--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                model = "target/qwen4-model.py"
                anchor = '            observe_target_layer("layer10.attention_input", block_input)\n'
                edit(model, anchor, anchor + """            observe_target_layer("layer10.attention_hc.residual", hidden_states)
            observe_target_layer("layer10.attention_hc.injection", injection)
""")
                anchor = "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n"
                edit(model, anchor, """        if self.layer_idx == 10:
            observe_target_layer("layer10.mlp_hc.residual_in", hidden_states)
            observe_target_layer("layer10.mlp_hc.attention", attn_out)
            observe_target_layer("layer10.mlp_hc.injection_in", injection)
""" + anchor)
                anchor = '            observe_target_layer("layer10.mlp_input", block_input)\n'
                edit(model, anchor, anchor + """            observe_target_layer("layer10.mlp_hc.residual_out", hidden_states)
            observe_target_layer("layer10.mlp_hc.injection_out", injection)
""")
                anchor = '            observe_first_decode(f"exit.{layer_idx:02d}", block_output)\n'
                edit(model, anchor, anchor + """            if layer_idx <= 10:
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer(f"carry.{layer_idx:02d}.residual", hidden_states)
                observe_target_layer(f"carry.{layer_idx:02d}.injection", injection)
""")
            if sys.argv[8] in ("--causal-pair-qkv-hc-block10", "--causal-pair-qkv-apply-hc-block10", "--causal-pair-qkv-trace-block15", "--causal-pair-qkv-out-block15", "--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                path_hc = "target/hyperconnection.py"
                anchor = '        trace_successor_mlp = successor_mlp_layer is not None\n'
                edit(path_hc, anchor, anchor + """        trace_hc10 = self.input_mix_weight_up.prefix.endswith(
            ".layers.10.mlp_hyper_connection.input_mix_weight_up"
        )
        if trace_hc10:
            from qwen_r9700_lab.qwen4_forced_worker import (
                capture_first_decode_qkv, record_first_decode_hc10_route,
            )
""")
                anchor = '            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(\n'
                edit(path_hc, anchor, """            if trace_hc10:
                record_first_decode_hc10_route("fused")
""" + anchor)
                anchor = '        hidden_states, xn = hc_combine_norm(\n'
                edit(path_hc, anchor, """        if trace_hc10:
            record_first_decode_hc10_route("decomposed")
""" + anchor)
                anchor = '        if trace_successor_mlp:\n            observe_target_layer(f"successor.layer{successor_mlp_layer}.mlp.norm", xn)'
                edit(path_hc, anchor, """        if trace_hc10:
            observe_target_layer("layer10.hc_mix.norm", xn)
""" + anchor)
                anchor = '            if block2_site:\n                observe_target_layer(block2_site + "down_packed", down_and_injection)'
                edit(path_hc, anchor, """            if trace_hc10:
                observe_target_layer("layer10.hc_mix.down_packed", down_and_injection)
                capture_first_decode_qkv(
                    xn, self.input_mix_weight_down_block_inject.weight, down_and_injection,
                    input_width=8192, output_width=272, part="down",
                )
""" + anchor)
                anchor = '        if trace_successor_mlp:\n            observe_target_layer(f"successor.layer{successor_mlp_layer}.mlp.silu", lowrank)'
                edit(path_hc, anchor, """        if trace_hc10:
            observe_target_layer("layer10.hc_mix.silu", lowrank)
""" + anchor)
                anchor = '        gate = replay_projection_family(hc_prefix, "up", lowrank, gate)\n'
                edit(path_hc, anchor, """        if trace_hc10:
            observe_target_layer("layer10.hc_mix.up", gate)
            capture_first_decode_qkv(
                lowrank, self.input_mix_weight_up.weight, gate,
                input_width=256, output_width=8192, part="up",
            )
""" + anchor)
                anchor = '        if trace_hc8:\n            observe_target_layer("attn_hc8.mixed", block_input)'
                edit(path_hc, anchor, """        if trace_hc10:
            observe_target_layer("layer10.hc_mix.mixed", block_input)
""" + anchor)
            if sys.argv[8] in ("--causal-pair-qkv-apply-hc-block10", "--causal-pair-qkv-trace-block15", "--causal-pair-qkv-out-block15", "--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                anchor = '            if block2_site:\n                observe_target_layer(block2_site + "down_packed", down_and_injection)'
                edit(path_hc, anchor, """            if trace_hc10:
                from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_hc10

                down_and_injection = intervene_first_decode_hc10(
                    xn, self.input_mix_weight_down_block_inject.weight, down_and_injection,
                )
                observe_target_layer("layer10.hc_mix.down_effective", down_and_injection)
""" + anchor)
            if sys.argv[8] in ("--causal-pair-qkv-trace-block15", "--causal-pair-qkv-out-block15", "--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                anchor = "            if layer_idx <= 10:\n"
                edit("target/qwen4-model.py", anchor, "            if layer_idx <= 15:\n")
                anchor = '    _capture_successor_dense(inputs, weight, output, kind, {"qkv": 4608, "out": 2048}[kind],\n                             "qsa15", _SUCCESSOR_QSA15_FRAMES)'
                edit(observer, anchor, """    if kind == "qkv":
        from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

        capture_first_decode_qkv(inputs, weight, output, part="qsa15")
""" + anchor)
            if sys.argv[8] in ("--causal-pair-qkv-out-block15", "--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                anchor = '    if kind == "qkv":\n        from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv\n\n        capture_first_decode_qkv(inputs, weight, output, part="qsa15")\n'
                edit(observer, anchor, anchor + """    elif kind == "out":
        from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

        capture_first_decode_qkv(inputs, weight, output, output_width=2048, part="qsa15-out")
""")
            if sys.argv[8] in ("--causal-pair-qkv-apply-block15", "--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                anchor = '                capture_successor_qsa15(input_parallel, self.weight, output_parallel, kind="out")\n'
                edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_output

                output_parallel = intervene_first_decode_output(input_parallel, self.weight, output_parallel)
                observe_target_layer("qsa15.out_effective", output_parallel)
""")
            if sys.argv[8] in ("--causal-pair-qkv-trace-block17", "--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                edit("target/qwen4-model.py", "            if layer_idx <= 15:\n", "            if layer_idx <= 17:\n")
                for stage, value in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                                     ("mlp_input", "block_input"), ("mlp_result", "mlp_out")):
                    prefix = "        if self.layer_idx == 15:\n"
                    if stage == "attention_result":
                        prefix += "            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual\n\n"
                    anchor = prefix + f'            observe_target_layer("layer15.{stage}", {value})\n'
                    edit("target/qwen4-model.py", anchor, f"""        if self.layer_idx == 17:
            observe_target_layer("layer17.{stage}", {value})
""" + anchor)
                anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(17, hidden_states, projected_states_qkvz)\n'
                edit("target/qwen_gdn_linear_attn.py", anchor, """                from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer("gdn17.qkvz_raw", projected_states_qkvz)
                capture_first_decode_qkv(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                    output_width=6144, part="gdn17-qkvz",
                )
""" + anchor + '                observe_target_layer("gdn17.qkvz_effective", projected_states_qkvz)\n')
                anchor = '            observe_target_layer("gdn17.out_local", output_parallel)\n'
                edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            observe_target_layer("gdn17.projection_input", input_parallel)
            capture_first_decode_qkv(
                input_parallel, self.weight, output_parallel, output_width=2048, part="gdn17-out",
            )
""")
            if sys.argv[8] in ("--causal-pair-qkv-trace-block16", "--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                model = "target/qwen4-model.py"
                anchor = '            observe_target_layer("layer15.attention_input", block_input)\n'
                edit(model, anchor, anchor + """        if self.layer_idx == 16:
            observe_target_layer("layer16.attention_hc.residual", hidden_states)
            observe_target_layer("layer16.attention_hc.injection", injection)
""")
                anchor = "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n"
                edit(model, anchor, """        if self.layer_idx == 16:
            observe_target_layer("layer16.mlp_hc.residual_in", hidden_states)
            observe_target_layer("layer16.mlp_hc.attention", attn_out)
            observe_target_layer("layer16.mlp_hc.injection_in", injection)
""" + anchor)
                anchor = '            observe_target_layer("layer16.mlp_input", block_input)\n'
                edit(model, anchor, anchor + """            observe_target_layer("layer16.mlp_hc.residual_out", hidden_states)
            observe_target_layer("layer16.mlp_hc.injection_out", injection)
""")
                gdn = new / "target/qwen_gdn_linear_attn.py"
                source = gdn.read_text()
                anchor = '            if self.prefix.endswith(".layers.17.linear_attn"):\n                site_prefix = "gdn17."\n'
                if source.count(anchor) != 2:
                    raise ValueError("Expected two GDN16 core observer anchors")
                updated = source.replace(anchor, anchor + """            if self.prefix.endswith(".layers.16.linear_attn"):
                site_prefix = "block16gdn."
""")
                guard = "'.layers.14.linear_attn', '.layers.17.linear_attn'"
                if updated.count(guard) != 3:
                    raise ValueError("Expected matching Block 16 observer route guards")
                updated = updated.replace(guard, "'.layers.14.linear_attn', '.layers.16.linear_attn', '.layers.17.linear_attn'")
                compile(updated, str(gdn), "exec")
                gdn.write_text(updated)
                anchor = '                observe_target_layer("successor.layer16.qkvz_raw", projected_states_qkvz)\n'
                edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

                capture_first_decode_qkv(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                    output_width=6144, part="gdn16-qkvz",
                )
""")
                anchor = '            observe_target_layer("gdn16.out_local", output_parallel)\n'
                edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            capture_first_decode_qkv(
                input_parallel, self.weight, output_parallel, output_width=2048, part="gdn16-out",
            )
""")
            if sys.argv[8] in ("--causal-pair-qkv-apply-block16", "--causal-pair-qkv-trace-block19"):
                anchor = '                observe_target_layer("successor.layer16.out_effective", output_parallel)\n'
                edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_output

                output_parallel = intervene_first_decode_output(input_parallel, self.weight, output_parallel, layer=16)
                observe_target_layer("gdn16.out_canonical", output_parallel)
""")
            if sys.argv[8] == "--causal-pair-qkv-trace-block19":
                edit("target/qwen4-model.py", "            if layer_idx <= 17:\n", "            if layer_idx <= 19:\n")
                anchor = '        observe_qsa("raw-qkv", qkv)\n'
                edit("target/qsa.py", anchor, anchor + """        if ".layers.19." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            capture_first_decode_qkv(hidden_states, self.qkv_proj.weight, qkv, part="qsa19")
""")
                anchor = '            observe_target_layer("qsa19.out_local", output_parallel)\n'
                edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            capture_first_decode_qkv(input_parallel, self.weight, output_parallel,
                                     output_width=2048, part="qsa19-out")
""")
            admission = package.parents[1] / "native/stock_order/paired_admission.py"
            shutil.copyfile(admission, new / "target/paired_admission.py")
            pair_id, = re.findall(r'^PAIR_ID = "(ie004-pair-[a-f0-9]{16})"$', module.read_text(), re.M)
            plan = new / "admission/ie024-paired-admission.json"
            plan.parent.mkdir(exist_ok=True)
            plan.write_text(json.dumps([f"{pair_id}-{i}" for i in (0, 1)]))
            records.append(plan)
            path_qsa = "target/qsa.py"
            anchor = '            qkv = substitute_successor_qsa3_qkv(hidden_states, self.qkv_proj.weight, qkv)\n'
            edit(path_qsa, anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_qkv

            qkv = intervene_first_decode_qkv(hidden_states, self.qkv_proj.weight, qkv)
""")
        if head_trace:
            anchor = "        if captures_final_mixer_boundary():\n            observe_target_layer(\"final.multistream\", multi_hidden)"
            edit(model, anchor, """        observe_first_decode("final.multistream", multi_hidden)
        observe_first_decode("final.sample", sample_hidden_states)
""" + anchor)
            anchor = "        logits = self._apply_head(lm_head, hidden_states, embedding_bias)\n        from vllm.v1.worker.gpu.radiance_grouped_observer"
            edit("target/logits_processor.py", anchor, """        from qwen_r9700_lab.qwen4_forced_worker import (
            authenticate_first_decode_head_weight, observe_first_decode,
        )

        authenticate_first_decode_head_weight(lm_head.weight)
        observe_first_decode("head.input", hidden_states)
        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        observe_first_decode("head.local", logits)
        from vllm.v1.worker.gpu.radiance_grouped_observer""")
        evidence = new / "observer/forced-mode"
        evidence.mkdir(mode=0o700)
        os.chown(evidence, *owner)
        worker_history = evidence.parent / "forced-history"
        worker_history.mkdir(mode=0o700)
        os.chown(worker_history, *owner)
        mount = ' -v "$context/model_runner.py:/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro"'
        additions = (
            ' -e PYTHONPATH=/ie004-tools',
            ' -v "$context/../gate/forced-tools:/ie004-tools:ro"',
            ' -v "$context/../observer/forced-mode:/ie004-evidence"',
            ' -v "$context/../observer/forced-history:/ie004-history:ro"',
        )
        edit(path, mount, ((" " + chr(92) + "\n").join(additions)) + " " + chr(92) + "\n" + mount)
        from shlex import quote
        edit("run.sh", runner,
             f'  PYTHONPATH="$r/gate/forced-tools" timeout -k 10 720 python3 "$r/gate/check_qwen4_stock_modes.py" '
             f'{mode} {quote(str(shared))} "$r/observer/forced-mode" "$r/mode-results.json"'
             + (" --peer-plan " + quote(sys.argv[10]) if peer_trial else
                " " + ("--trace-pair-block3" if sys.argv[8].startswith("--causal-pair-qkv") else sys.argv[8])
                + " --peer-plan " + quote(sys.argv[9]) if trace_pair else " " + sys.argv[8] if sys.argv[8:] else "")
             + (" --seed-task " + quote(heldout_task) if heldout_task else "")
             + (" --capture-mixed-operands" if peer_capture else ""))
    else:
        edit("run.sh", runner,
             f'  timeout -k 10 720 python3 "$r/gate/check_qwen4_stock_modes.py" {mode} "$r/mode-results.json"')
elif sys.argv[3:] == ["--stock-independent-prefill-v2"]:
    edit("gate/check_qwen4_packaged_answer_holdouts.py", "TASKS = {", """TASKS = {
    "python-arithmetic-v2": ("Evaluate Python code. x = 7; y = 4; print(x * y + 6)", "34"),
""".rstrip())
    edit("gate/run_resident_panels.py",
         '"--holdout-tasks", "csharp-checked", "python-arithmetic"',
         '"--holdout-tasks", "csharp-checked", "python-arithmetic-v2"')
elif sys.argv[3:4] == ["--trace-grouped-window-moe30-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["gdn30_receipts"]) != 6
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 30 MoE trace requires the graded projection corrections")
    marker = new / "observer/forced-mode/first-decode-panel-moe30-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        trace_moe5 = self.layer_name.endswith(".layers.5.mlp.experts")\n'
    edit("target/moe_runner.py", anchor, """        if self.layer_name.endswith(".layers.30.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp30.input", hidden_states)
            observe_target_layer("mlp30.router_logits", router_logits)
""" + anchor)
    anchor = '        if self.layer_name.endswith(".layers.28.mlp.experts"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n            observe_target_layer("mlp28.routed_output", fused_output)\n'
    edit("target/moe_runner.py", anchor, anchor + """        if self.layer_name.endswith(".layers.30.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp30.routed_output", fused_output)
            if shared_output is not None:
                observe_target_layer("mlp30.shared_output", shared_output)
""")
    anchor = '        if prefix.endswith(".layers.26.mlp"):\n'
    edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.30.mlp") and self.shared_expert is not None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def observe_shared30(kind, site):
                def capture(module, inputs, output):
                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                    value = output[0] if isinstance(output, tuple) else output
                    observe_target_layer(site, value)
                    if kind == "down":
                        observe_target_layer("mlp30.shared_down_input", inputs[0])
                    capture_panel_shared5_projection(inputs[0], module.weight, value, layer=30, kind=kind)

                return capture

            self.shared_expert.gate_up_proj.register_forward_hook(
                observe_shared30("gate-up", "mlp30.shared_gate_up"),
            )
            self.shared_expert.down_proj.register_forward_hook(
                observe_shared30("down", "mlp30.shared_down"),
            )
            self.shared_expert.expert_gate.register_forward_hook(
                lambda _module, _inputs, output: observe_target_layer(
                    "mlp30.shared_gate", output[0] if isinstance(output, tuple) else output,
                ),
            )
"""+anchor)
elif sys.argv[3:4] == ["--apply-grouped-window-hc35-packed"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or report["position"] != 50
            or not baseline["hc35_packed_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or set(report["ranks"]) != {"0", "1"}):
        raise ValueError("Block 35 packed replay requires the graded native operands")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"hc35-packed-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, cell in report["ranks"].items():
        payload = cell["payload"]
        name = f"hc35-packed-position-50-rank-{rank}.bf16"
        if (not cell["input_exact"] or cell["certified_words_per_arm"] != 272 or payload["name"] != name
                or cell["stock_placement_indices"] != [104]
                or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [104]}):
            raise ValueError("Block 35 packed certificate changed the authorized low-rank word")
        raw = (reference / name).read_bytes()
        if len(raw) != 544 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 35 packed reference is corrupt")
        staged[name] = raw
        marker = f"hc35-packed-r{rank}-causal"
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                capture_panel_hc35_packed(xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)\n'
    edit("target/hyperconnection.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                for scope in ("hc35-packed-r0", "hc35-packed-r1"):
                    down_and_injection = intervene_panel_gdn2_producer(
                        xn, self.input_mix_weight_down_block_inject.weight, down_and_injection, layer=scope,
                    )
                observe_target_layer(hc22_site + "down_effective", down_and_injection)
""")
elif sys.argv[3:4] == ["--capture-grouped-window-hc35-packed"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or any(sites[0] != "layer35.mlp_hc_down"
                   for sites in baseline["score_window"]["50"]["different_hc35_operator_boundaries"].values())):
        raise ValueError("Block 35 packed capture requires the graded down-projection difference")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-hc35-packed.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            down_and_injection = self.input_mix_weight_down_block_inject(xn)\n            if trace_hc10:\n'
    edit("target/hyperconnection.py", anchor, """            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            if hc22_site == "layer35.mlp_hc_":
                from qwen_r9700_lab.qwen4_forced_worker import capture_panel_hc35_packed

                observe_target_layer(hc22_site + "down_packed", down_and_injection)
                capture_panel_hc35_packed(xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)
            if trace_hc10:
""")
elif sys.argv[3:4] == ["--trace-grouped-window-hc35-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["moe35_operators_frozen"]
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or any("mlp35.input" not in sites
                   for sites in baseline["score_window"]["50"]["different_moe35_operator_boundaries"].values())):
        raise ValueError("Block 35 HyperConnection capture requires the graded expert-input difference")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-hc35-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            for layer in (22, 23, 24, 25, 26, 27, 28, 31, 37) for branch in ("attn", "mlp")\n'
    edit("target/hyperconnection.py", anchor, anchor.replace("31, 37", "31, 35, 37")
         + '            if layer != 35 or branch == "mlp"\n')
    anchor = '        block_input = hc_gate_mix(xn, gate, self.hc_count)\n        if trace_hc10:\n'
    edit("target/hyperconnection.py", anchor, """        block_input = hc_gate_mix(xn, gate, self.hc_count)
        if hc22_site == "layer35.mlp_hc_":
            observe_target_layer(hc22_site + "mixed", block_input)
        if trace_hc10:
""")

elif sys.argv[3:4] == ["--apply-grouped-window-gdn36-successor-output"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    projection, = report["results"]
    if (report["run"] != old.name or baseline["run"] != old.name
            or (projection["layer"], projection["position"]) != (36, 51)
            or not all(projection["reduced_equals_rounded_stock_sum"].values())
            or not baseline["block36_successor_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or set(projection["ranks"]) != {"0", "1"}):
        raise ValueError("Block 36 output replay requires the graded projection and reduction evidence")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"gdn36-successor-output-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, expected in ((0, {"solo": [1637, 1863], "grouped": []}),
                           (1, {"solo": [584, 1049, 1372], "grouped": [584]})):
        cell = projection["ranks"][str(rank)]
        payload = cell["payload"]
        name = f"post-packed-out-layer-36-position-51-rank-{rank}.bf16"
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Block 36 output certificate changed the authorized coordinate")
        raw = (reference / name).read_bytes()
        if len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 36 output reference is corrupt")
        staged[name] = raw
        marker = f"gdn36-successor-out-r{rank}-causal"
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                    capture_panel_frontier_output(36, input_parallel, self.weight, output_parallel, position=51)\n'
    edit("target/linear.py", anchor, anchor + """                    from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                    for scope in ("gdn36-successor-out-r0", "gdn36-successor-out-r1"):
                        output_parallel = intervene_panel_gdn2_producer(
                            input_parallel, self.weight, output_parallel, layer=scope,
                        )
                    observe_target_layer("gdn36.successor_out_effective", output_parallel)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn38-output"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    projection, = report["results"]
    if (report["run"] != old.name or baseline["run"] != old.name
            or (projection["layer"], projection["position"]) != (38, 50)
            or not all(projection["reduced_equals_rounded_stock_sum"].values())
            or not baseline["block38_residual_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or set(projection["ranks"]) != {"0", "1"}):
        raise ValueError("Block 38 output replay requires the graded projection and reduction evidence")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"gdn38-output-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, coordinate in ((0, 2036), (1, 1255)):
        cell = projection["ranks"][str(rank)]
        payload = cell["payload"]
        name = f"post-packed-out-layer-38-position-50-rank-{rank}.bf16"
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [coordinate]}):
            raise ValueError("Block 38 output certificate changed the authorized coordinate")
        raw = (reference / name).read_bytes()
        if len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 38 output reference is corrupt")
        staged[name] = raw
        marker = f"gdn38-out-r{rank}-causal"
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                    capture_panel_frontier_output(38, input_parallel, self.weight, output_parallel, position=50)\n'
    edit("target/linear.py", anchor, anchor + """                    from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                    for scope in ("gdn38-out-r0", "gdn38-out-r1"):
                        output_parallel = intervene_panel_gdn2_producer(
                            input_parallel, self.weight, output_parallel, layer=scope,
                        )
                    observe_target_layer("gdn38.out_effective", output_parallel)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-qsa39-successor"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or len(baseline["shared36_receipts"]) != 4
            or any(sites[0] != "exit.39" for sites in baseline["score_window"]["51"]["different_boundaries"].values())):
        raise ValueError("Block 39 successor capture requires the graded Block 36 replay")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-qsa39-successor.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=39)\n'
    edit("target/qsa.py", anchor, anchor + """            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=39, successor=True)
""")
    anchor = '                        capture_panel_frontier_output(39, input_parallel, self.weight, output_parallel, position=50)\n'
    edit("target/linear.py", anchor, anchor + """                        capture_panel_frontier_output(39, input_parallel, self.weight, output_parallel, position=51)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-qsa31-successor"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or len(baseline["gdn28_successor_receipts"]) != 2
            or any(sites[0] != "exit.31" for sites in baseline["score_window"]["51"]["different_boundaries"].values())):
        raise ValueError("Block 31 successor capture requires the graded Block 28 replay")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-qsa31-successor.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=31)\n'
    edit("target/qsa.py", anchor, anchor + """            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=31, successor=True)
""")
    anchor = '                capture_panel_frontier_output(31, input_parallel, self.weight, output_parallel, position=50)\n'
    edit("target/linear.py", anchor, anchor + """                capture_panel_frontier_output(31, input_parallel, self.weight, output_parallel, position=51)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn28-successor"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or report["position"] != 51
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or len(baseline["gdn25_z_receipts"]) != 2):
        raise ValueError("Block 28 successor replay requires the graded position 51 input")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    rank = report["ranks"]["1"]
    cell = dict(rank["positions"]["51"], weight_sha256=rank["weight_sha256"])
    payload = cell["payload"]
    name = "gdn-qkvz-layer-28-position-51-rank-1.bf16"
    raw = (reference / name).read_bytes()
    if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
            or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [771]}
            or len(raw) != 12288 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]):
        raise ValueError("Block 28 successor certificate changed scope or output")
    for name, data in (
        (name, raw),
        ("gdn28-successor-packed-baseline.json", json.dumps(baseline["focal_logit_sha256"]).encode()),
        ("gdn28-successor-packed-causal-certificate.json", json.dumps(cell).encode()),
        ("first-decode-panel-gdn28-successor-packed-causal", b""),
    ):
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                observe_decode_panel("gdn28.qkvz_raw", projected_states_qkvz)\n'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                projected_states_qkvz = intervene_panel_gdn2_producer(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer="gdn28-successor",
                )
                observe_decode_panel("gdn28.successor_packed_effective", projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn25-successor-z"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "z-certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name
            or (report["position"], report["rank"], report["coordinate"]) != (51, 1, 5805)
            or report["stock_vs_reference_indices"] != {"solo": [5805], "grouped": []}
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or len(baseline["shared21_receipts"]) != 2):
        raise ValueError("Block 25 output-gate replay requires the graded position 51 scope")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {
        "gdn25-successor-z-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode(),
        "gdn25-successor-z-causal-certificate.json": json.dumps(report).encode(),
        "first-decode-panel-gdn25-successor-z-causal": b"",
    }
    for arm in ("solo", "grouped"):
        cell = report["arm_payloads"][arm]
        name = f"gdn25-successor-z-{arm}.bf16"
        raw = (reference / name).read_bytes()
        if cell["name"] != name or len(raw) != 12288 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]:
            raise ValueError("Block 25 output-gate replay payload changed")
        staged[name] = raw
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                observe_decode_panel("gdn25.effective_qkvz_causal", projected_states_qkvz)\n'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                if self.gqa_interleaved_layout or (self.key_dim * 2 + self.value_dim) // self.tp_size != 4096:
                    raise ValueError("Block 25 diagnostic requires the verified non-interleaved QKV/Z split")
                projected_states_qkvz = intervene_panel_gdn2_producer(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer="gdn25-successor-z",
                )
                observe_decode_panel("gdn25.successor_z_effective", projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-shared36-gate-up"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or report["position"] != 51
            or not baseline["moe36_operators_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 36 shared replay requires the graded expert observations")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"shared36-gate-up-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, expected in ((0, {"solo": [225], "grouped": []}), (1, {"solo": [], "grouped": [507]})):
        cell = report["shared"]["gate-up"][str(rank)]
        payload = cell["payload"]
        name = f"shared36-gate-up-position-51-rank-{rank}.bf16"
        raw = (reference / name).read_bytes()
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected
                or len(raw) != 1024 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]):
            raise ValueError("Block 36 shared replay reference changed the certified word")
        marker = f"shared36-r{rank}-gate-up-causal"
        staged[name] = raw
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                    capture_panel_shared5_projection(inputs[0], module.weight, value, layer=36, kind=kind)\n'
    edit("target/qwen4-model.py", anchor, anchor + """                    if kind == "gate-up":
                        from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                        for scope in ("shared36-r0", "shared36-r1"):
                            value = intervene_panel_gdn2_producer(inputs[0], module.weight, value, layer=scope)
                        observe_target_layer("mlp36.shared_gate_up_effective", value)
                        return (value, *output[1:]) if isinstance(output, tuple) else value
""")
elif sys.argv[3:4] == ["--apply-grouped-window-shared21-gate-up"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "moe-certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or report["position"] != 51
            or not baseline["block21_successor_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 21 gate-up replay requires the graded successor observations")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    cell = report["shared"]["gate-up"]["1"]
    payload = cell["payload"]
    name = "shared21-gate-up-position-51-rank-1.bf16"
    raw = (reference / name).read_bytes()
    if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
            or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [368]}
            or len(raw) != 1024 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]):
        raise ValueError("Block 21 gate-up replay reference changed the certified word")
    for name, data in (
        (name, raw),
        ("shared21-gate-up-causal-baseline.json", json.dumps(baseline["focal_logit_sha256"]).encode()),
        ("shared21-gate-up-causal-certificate.json", json.dumps(cell).encode()),
        ("first-decode-panel-shared21-gate-up-causal", b""),
    ):
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                    capture_panel_shared5_projection(inputs[0], _module.weight, replayed, layer=21)\n'
    edit("target/qwen4-model.py", anchor, anchor + """                    from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                    replayed = intervene_panel_gdn2_producer(inputs[0], _module.weight, replayed, layer="shared21")
                    observe_target_layer("mlp21.shared_gate_up_effective", replayed)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-block21-successor"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["gdn21_successor_receipts"]) != 2
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or any(sites[0] != "exit.21" for sites in baseline["score_window"]["51"]["different_boundaries"].values())):
        raise ValueError("Block 21 successor trace requires the graded state-preserving replay")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-block21-successor-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            down_and_injection = self.input_mix_weight_down_block_inject(xn)\n            if hc22_site == "layer39.attn_hc_":\n'
    edit("target/hyperconnection.py", anchor, """            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            if trace_mlp21:
                from qwen_r9700_lab.qwen4_forced_worker import capture_panel_hc35_packed

                observe_target_layer("layer21.hc_down_packed", down_and_injection)
                capture_panel_hc35_packed(xn, self.input_mix_weight_down_block_inject.weight, down_and_injection, layer=21)
            if hc22_site == "layer39.attn_hc_":
""")
    anchor = '        if self.layer_name.endswith(".layers.28.mlp.experts"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n            observe_target_layer("mlp28.routed_output", fused_output)\n'
    edit("target/moe_runner.py", anchor, anchor + """        if self.layer_name.endswith(".layers.21.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp21.routed_output", fused_output)
""")
    anchor = '                    observe_target_layer("mlp21.shared_gate_up", replayed)\n'
    edit("target/qwen4-model.py", anchor, anchor + """                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                    capture_panel_shared5_projection(inputs[0], _module.weight, replayed, layer=21)
""")
    anchor = '                self.shared_expert.down_proj.register_forward_hook(shared_stage("mlp21.shared_down"))\n'
    edit("target/qwen4-model.py", anchor, anchor + """                def capture_down(module, inputs, output):
                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                    value = output[0] if isinstance(output, tuple) else output
                    capture_panel_shared5_projection(inputs[0], module.weight, value, layer=21, kind="down")

                self.shared_expert.down_proj.register_forward_hook(capture_down)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn21-successor"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name
            or (report["layer"], report["position"], report["rank"], report["coordinate"]) != (21, 51, 1, [1607])
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or len(baseline["head50_receipts"]) != 4):
        raise ValueError("Block 21 successor replay requires the bound native witness and exact prior row")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    name = "gdn21-recurrent-position-51-rank-1.bf16"
    raw = (reference / name).read_bytes()
    if report["payload"] != name or len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != report["reference_sha256"]:
        raise ValueError("Block 21 successor reference changed")
    for name, data in (
        (name, raw),
        ("gdn21-successor-recurrent-causal.json", json.dumps(report).encode()),
        ("gdn21-successor-baseline.json", json.dumps(baseline["focal_logit_sha256"]).encode()),
    ):
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
elif sys.argv[3:4] == ["--apply-grouped-window-head51"] and len(sys.argv) == 8:
    worker, certificate, payload_dir, grade = map(Path, sys.argv[4:8])
    report = json.loads(certificate.read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or report["position"] != 51
            or report["vocab_size"] != 248320 or not report["rank_assembly_matches_raw_logits"]
            or len(baseline["qsa39_successor_receipts"]) != 4 or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or set(report["ranks"]) != {"0", "1"}):
        raise ValueError("Successor head replay requires the certified full-vocabulary comparison")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"head51-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    assembled = hashlib.sha256()
    for rank in (0, 1):
        cell = report["ranks"][str(rank)]
        raw = (payload_dir / f"rank-{rank}.raw").read_bytes()
        if (len(raw) != 248320 or cell["certified_words"] != 124160
                or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]):
            raise ValueError("Canonical vocabulary payload changed")
        assembled.update(raw)
        staged[f"canonical-head51-rank-{rank}.raw"] = raw
    report["assembled_reference_sha256"] = assembled.hexdigest()
    staged["head51-canonical.json"] = json.dumps(report).encode()
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
elif sys.argv[3:4] == ["--apply-grouped-window-successor-head"] and len(sys.argv) == 8:
    worker, certificate, payload_dir, grade = map(Path, sys.argv[4:8])
    report = json.loads(certificate.read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or report["position"] != 50
            or report["vocab_size"] != 248320 or not report["rank_assembly_matches_raw_logits"]
            or len(baseline["gdn38_receipts"]) != 4 or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or set(report["ranks"]) != {"0", "1"}):
        raise ValueError("Successor head replay requires the certified full-vocabulary comparison")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"successor-head-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    assembled = hashlib.sha256()
    for rank in (0, 1):
        cell = report["ranks"][str(rank)]
        raw = (payload_dir / f"rank-{rank}.raw").read_bytes()
        if (len(raw) != 248320 or cell["certified_words"] != 124160
                or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]):
            raise ValueError("Canonical vocabulary payload changed")
        assembled.update(raw)
        staged[f"canonical-head50-rank-{rank}.raw"] = raw
    report["assembled_reference_sha256"] = assembled.hexdigest()
    staged["successor-head-canonical.json"] = json.dumps(report).encode()
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '        logits = intervene_first_decode_vocabulary(hidden_states, logits)\n'
    edit("target/logits_processor.py", anchor, anchor + """        from qwen_r9700_lab.qwen4_forced_worker import intervene_successor_head

        logits = intervene_successor_head(lm_head.weight, hidden_states, logits)
""")
elif sys.argv[3:4] == ["--capture-grouped-window-head51"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or len(baseline["qsa39_successor_receipts"]) != 4
            or any(sites != ["head.local"]
                   for sites in baseline["score_window"]["51"]["different_boundaries"].values())):
        raise ValueError("Position 51 head capture requires a graded vocabulary-only difference")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-head51"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--capture-grouped-window-successor-head"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or len(baseline["gdn38_receipts"]) != 4
            or any(sites != ["head.local"]
                   for sites in baseline["score_window"]["50"]["different_boundaries"].values())):
        raise ValueError("Successor head capture requires a graded vocabulary-only difference")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-successor-head"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-grouped-window-block38-residual"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or any(sites != ["carry.38.residual"]
                   for sites in baseline["score_window"]["50"]["different_tail_residual_boundaries"].values())):
        raise ValueError("Block 38 trace requires the graded residual-only tail divergence")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-block38-residual.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            for layer in (22, 23, 24, 25, 26, 27, 28, 31, 35, 37, 39) for branch in ("attn", "mlp")\n'
    edit("target/hyperconnection.py", anchor, anchor.replace("37, 39", "37, 38, 39"))
    anchor = '        if hc22_site in ("layer35.mlp_hc_", "layer39.attn_hc_"):\n'
    edit("target/hyperconnection.py", anchor, anchor.replace('"layer39.attn_hc_"', '"layer38.attn_hc_", "layer38.mlp_hc_", "layer39.attn_hc_"'))
    anchor = '                observe_target_layer(f"gdn{tail_layer}.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """                if tail_layer == 38 and self.bias is None:
                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

                    capture_panel_frontier_output(38, input_parallel, self.weight, output_parallel, position=50)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-tail-residual"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["attn_hc39_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16
            or any(sites[0] != "layer39.attn_hc_residual_in"
                   for sites in baseline["score_window"]["50"]["different_attn_hc39_operator_boundaries"].values())):
        raise ValueError("Tail residual capture requires the graded unequal incoming residual")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-tail-residual.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            if layer_idx <= 31:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n'
    edit("target/qwen4-model.py", anchor, anchor.replace("<= 31", "<= 38"))
elif sys.argv[3:4] == ["--trace-grouped-window-attn-hc39"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16
            or any(sites[0] != "qsa39.input"
                   for sites in baseline["score_window"]["50"]["different_block39_operator_boundaries"].values())):
        raise ValueError("Block 39 attention HyperConnection trace requires the unequal QSA inputs")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-attn-hc39-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    path = "target/hyperconnection.py"
    anchor = '            for layer in (22, 23, 24, 25, 26, 27, 28, 31, 35, 37) for branch in ("attn", "mlp")\n            if layer != 35 or branch == "mlp"\n'
    edit(path, anchor, anchor.replace("35, 37)", "35, 37, 39)")
         .replace('if layer != 35 or branch == "mlp"', 'if (layer != 35 or branch == "mlp") and (layer != 39 or branch == "attn")'))
    anchor = '            down_and_injection = self.input_mix_weight_down_block_inject(xn)\n            if hc22_site == "layer35.mlp_hc_":\n'
    edit(path, anchor, """            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            if hc22_site == "layer39.attn_hc_":
                from qwen_r9700_lab.qwen4_forced_worker import capture_panel_hc35_packed

                observe_target_layer(hc22_site + "down_packed", down_and_injection)
                capture_panel_hc35_packed(xn, self.input_mix_weight_down_block_inject.weight, down_and_injection, layer=39)
            if hc22_site == "layer35.mlp_hc_":
""")
    anchor = '        if hc22_site == "layer35.mlp_hc_":\n            observe_target_layer(hc22_site + "mixed", block_input)\n'
    edit(path, anchor, anchor.replace('== "layer35.mlp_hc_"', 'in ("layer35.mlp_hc_", "layer39.attn_hc_")'))
elif sys.argv[3:4] == ["--trace-grouped-window-block39-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["hc35_receipts"]) != 4
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 39 capture requires the graded Block 35 replay")
    marker = new / "observer/forced-mode/first-decode-panel-block39-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        trace_moe5 = self.layer_name.endswith(".layers.5.mlp.experts")\n'
    edit("target/moe_runner.py", anchor, """        if self.layer_name.endswith(".layers.39.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp39.input", hidden_states)
            observe_target_layer("mlp39.router_logits", router_logits)
""" + anchor)
    anchor = '        if self.layer_name.endswith(".layers.28.mlp.experts"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n            observe_target_layer("mlp28.routed_output", fused_output)\n'
    edit("target/moe_runner.py", anchor, anchor + """        if self.layer_name.endswith(".layers.39.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp39.routed_output", fused_output)
            if shared_output is not None:
                observe_target_layer("mlp39.shared_output", shared_output)
""")
    anchor = '        if prefix.endswith(".layers.26.mlp"):\n'
    edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.39.mlp") and self.shared_expert is not None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def observe_shared39(kind, site):
                def capture(module, inputs, output):
                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                    value = output[0] if isinstance(output, tuple) else output
                    observe_target_layer(site, value)
                    if kind == "down":
                        observe_target_layer("mlp39.shared_down_input", inputs[0])
                    capture_panel_shared5_projection(inputs[0], module.weight, value, layer=39, kind=kind)

                return capture

            self.shared_expert.gate_up_proj.register_forward_hook(
                observe_shared39("gate-up", "mlp39.shared_gate_up"),
            )
            self.shared_expert.down_proj.register_forward_hook(
                observe_shared39("down", "mlp39.shared_down"),
            )
            self.shared_expert.expert_gate.register_forward_hook(
                lambda _module, _inputs, output: observe_target_layer(
                    "mlp39.shared_gate", output[0] if isinstance(output, tuple) else output,
                ),
            )
"""+anchor)
    anchor = '        observe_qsa("raw-qkv", qkv)\n'
    edit("target/qsa.py", anchor, anchor + """        if ".layers.39." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa15_packed

            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=39)
""")
    anchor = '                    capture_qsa_operands(tail_layer, input_parallel, self.weight, output_parallel, kind="out")\n'
    edit("target/linear.py", anchor, anchor + """                    if tail_layer == 39:
                        from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

                        capture_panel_frontier_output(39, input_parallel, self.weight, output_parallel, position=50)
""")
    anchor = '        lowrank = hc_silu(lowrank, self.hc_count)\n        if trace_hc8:\n'
    edit("target/hyperconnection.py", anchor, """        lowrank = hc_silu(lowrank, self.hc_count)
        if trace_hc39:
            observe_target_layer("hc39.silu", lowrank)
        if trace_hc8:
""")
    anchor = '        block_input = hc_gate_mix(xn, gate, self.hc_count)\n        if hc22_site == "layer35.mlp_hc_":\n'
    edit("target/hyperconnection.py", anchor, """        block_input = hc_gate_mix(xn, gate, self.hc_count)
        if trace_hc39:
            observe_target_layer("hc39.mixed", block_input)
        if hc22_site == "layer35.mlp_hc_":
""")
elif sys.argv[3:4] == ["--trace-grouped-window-moe35-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or any(baseline["score_window"]["50"]["different_qsa35_operator_boundaries"].values())
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 35 MoE trace requires the graded exact QSA comparison")
    marker = new / "observer/forced-mode/first-decode-panel-moe35-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        trace_moe5 = self.layer_name.endswith(".layers.5.mlp.experts")\n'
    edit("target/moe_runner.py", anchor, """        if self.layer_name.endswith(".layers.35.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp35.input", hidden_states)
            observe_target_layer("mlp35.router_logits", router_logits)
""" + anchor)
    anchor = '        if self.layer_name.endswith(".layers.28.mlp.experts"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n            observe_target_layer("mlp28.routed_output", fused_output)\n'
    edit("target/moe_runner.py", anchor, anchor + """        if self.layer_name.endswith(".layers.35.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp35.routed_output", fused_output)
            if shared_output is not None:
                observe_target_layer("mlp35.shared_output", shared_output)
""")
    anchor = '        if prefix.endswith(".layers.26.mlp"):\n'
    edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.35.mlp") and self.shared_expert is not None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def observe_shared35(kind, site):
                def capture(module, inputs, output):
                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                    value = output[0] if isinstance(output, tuple) else output
                    observe_target_layer(site, value)
                    if kind == "down":
                        observe_target_layer("mlp35.shared_down_input", inputs[0])
                    capture_panel_shared5_projection(inputs[0], module.weight, value, layer=35, kind=kind)

                return capture

            self.shared_expert.gate_up_proj.register_forward_hook(
                observe_shared35("gate-up", "mlp35.shared_gate_up"),
            )
            self.shared_expert.down_proj.register_forward_hook(
                observe_shared35("down", "mlp35.shared_down"),
            )
            self.shared_expert.expert_gate.register_forward_hook(
                lambda _module, _inputs, output: observe_target_layer(
                    "mlp35.shared_gate", output[0] if isinstance(output, tuple) else output,
                ),
            )
"""+anchor)
elif sys.argv[3:4] == ["--trace-grouped-window-moe36-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["gdn36_successor_receipts"]) != 4
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 36 MoE trace requires the graded GDN output replay")
    marker = new / "observer/forced-mode/first-decode-panel-moe36-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        trace_moe5 = self.layer_name.endswith(".layers.5.mlp.experts")\n'
    edit("target/moe_runner.py", anchor, """        if self.layer_name.endswith(".layers.36.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp36.input", hidden_states)
            observe_target_layer("mlp36.router_logits", router_logits)
""" + anchor)
    anchor = '        if self.layer_name.endswith(".layers.28.mlp.experts"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n            observe_target_layer("mlp28.routed_output", fused_output)\n'
    edit("target/moe_runner.py", anchor, anchor + """        if self.layer_name.endswith(".layers.36.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp36.routed_output", fused_output)
            if shared_output is not None:
                observe_target_layer("mlp36.shared_output", shared_output)
""")
    anchor = '        if prefix.endswith(".layers.26.mlp"):\n'
    edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.36.mlp") and self.shared_expert is not None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def observe_shared36(kind, site):
                def capture(module, inputs, output):
                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                    value = output[0] if isinstance(output, tuple) else output
                    observe_target_layer(site, value)
                    if kind == "down":
                        observe_target_layer("mlp36.shared_down_input", inputs[0])
                    capture_panel_shared5_projection(inputs[0], module.weight, value, layer=36, kind=kind)

                return capture

            self.shared_expert.gate_up_proj.register_forward_hook(
                observe_shared36("gate-up", "mlp36.shared_gate_up"),
            )
            self.shared_expert.down_proj.register_forward_hook(
                observe_shared36("down", "mlp36.shared_down"),
            )
            self.shared_expert.expert_gate.register_forward_hook(
                lambda _module, _inputs, output: observe_target_layer(
                    "mlp36.shared_gate", output[0] if isinstance(output, tuple) else output,
                ),
            )
"""+anchor)
elif sys.argv[3:4] == ["--apply-grouped-window-gdn30-rank0"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or not report["after_packed"]
            or len(baseline["gdn30_receipts"]) != 4 or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 30 rank-zero replay requires the graded packed correction")
    output, = report["results"]
    cell = output["ranks"]["0"]
    payload = cell["payload"]
    name = "post-packed-out-layer-30-position-50-rank-0.bf16"
    if ((output["layer"], output["position"]) != (30, 50)
            or not all(output["reduced_equals_rounded_stock_sum"].values())
            or not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
            or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [1219]}):
        raise ValueError("Block 30 rank-zero certificate changed its authenticated row")
    raw = (reference / name).read_bytes()
    if len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
        raise ValueError("Block 30 rank-zero reference is corrupt")
    for filename, data in (
        (name, raw), ("gdn30-rank0-baseline.json", json.dumps(baseline["focal_logit_sha256"]).encode()),
        ("gdn30-out-rank0-causal-certificate.json", json.dumps(cell).encode()), ("first-decode-panel-gdn30-out-rank0-causal", b""),
    ):
        item = evidence / filename
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                observe_target_layer("gdn30.effective_out_causal", output_parallel)\n'
    edit("target/linear.py", anchor, """                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer="gdn30-out-rank0",
                )
""" + anchor)
elif sys.argv[3:4] == ["--apply-grouped-window-gdn30-operators"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or not baseline["gdn30_operators_frozen"]
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 30 replay requires the graded frozen projection capture")
    output, = report["results"]
    packed = report["packed_gdn30"]["0"]
    if ((output["layer"], output["position"]) != (30, 50)
            or not all(output["reduced_equals_rounded_stock_sum"].values())):
        raise ValueError("Block 30 certificate changed the observed TP reduction")
    staged = {"gdn30-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for marker, cell, name, size, expected in (
        ("gdn30-packed-causal", dict(packed["positions"]["50"], weight_sha256=packed["weight_sha256"]),
         "gdn-qkvz-layer-30-position-50-rank-0.bf16", 12288, {"solo": [92], "grouped": [92, 215, 5405]}),
        ("gdn30-out-causal", output["ranks"]["1"], "post-packed-out-layer-30-position-50-rank-1.bf16",
         4096, {"solo": [1264], "grouped": [1132, 1283, 1456]}),
    ):
        payload = cell["payload"]
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Block 30 certificate changed its row or coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 30 projection payload is corrupt")
        staged[name] = raw
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                observe_decode_panel("gdn30.qkvz_raw", projected_states_qkvz)\n'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                projected_states_qkvz = intervene_panel_gdn2_producer(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer="gdn30-packed",
                )
                observe_decode_panel("gdn30.effective_qkvz_causal", projected_states_qkvz)
""")
    anchor = '                capture_panel_frontier_output(30, input_parallel, self.weight, output_parallel, position=50)\n'
    edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer="gdn30-out",
                )
                observe_target_layer("gdn30.effective_out_causal", output_parallel)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-gdn30-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or set(baseline["shared28_receipts"]) != {"solo", "grouped"}
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 30 trace requires the graded Block 28 closure")
    marker = new / "observer/forced-mode/first-decode-panel-gdn30-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    for site, value in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                        ("mlp_input", "block_input")):
        anchor = f"""        if self.layer_idx == 30:
            from vllm.v1.worker.gpu.radiance_grouped_observer import captures_layer30_boundary
            if captures_layer30_boundary():
                observe_target_layer("layer30.{site}", {value})
"""
        edit("target/qwen4-model.py", anchor,
             f'        if self.layer_idx == 30:\n            observe_target_layer("layer30.{site}", {value})\n')
    anchor = '        if self.layer_idx == 28:\n            observe_target_layer("layer28.mlp_result", mlp_out)\n'
    edit("target/qwen4-model.py", anchor, anchor + (
        '        if self.layer_idx == 30:\n            observe_target_layer("layer30.mlp_result", mlp_out)\n'
    ))
    anchor = "            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            if self.prefix.endswith(".layers.30.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import observe_decode_panel

                observe_decode_panel("gdn30.qkvz_raw", projected_states_qkvz)
""")
    anchor = '            observe_target_layer("gdn30.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output(30, input_parallel, self.weight, output_parallel, position=50)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-block36-successor"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or len(baseline["qsa31_successor_receipts"]) != 4
            or any(sites[0] != "exit.36" for sites in baseline["score_window"]["51"]["different_boundaries"].values())):
        raise ValueError("Block 36 successor trace requires the graded Block 31 replay")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-block36-successor.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            for layer in (22, 23, 24, 25, 26, 27, 28, 31, 35, 37, 38, 39) for branch in ("attn", "mlp")\n'
    edit("target/hyperconnection.py", anchor, anchor.replace("35, 37", "35, 36, 37"))
    anchor = '        if hc22_site in ("layer35.mlp_hc_", "layer38.attn_hc_", "layer38.mlp_hc_", "layer39.attn_hc_"):\n'
    edit("target/hyperconnection.py", anchor, anchor.replace('"layer38.attn_hc_"', '"layer36.attn_hc_", "layer36.mlp_hc_", "layer38.attn_hc_"'))
    anchor = '            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            if self.prefix.endswith(".layers.36.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import observe_decode_panel

                observe_decode_panel("gdn36.qkvz_raw", projected_states_qkvz)
""")
    anchor = '                observe_target_layer(f"gdn{tail_layer}.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """                if tail_layer == 36 and self.bias is None:
                    from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

                    capture_panel_frontier_output(36, input_parallel, self.weight, output_parallel, position=51)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-qsa39-successor"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or report["position"] != 51 or baseline["run"] != old.name
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or not baseline["qsa39_successor_frozen"] or set(report["packed"]) != {"0", "1"}
            or any(sites[0] != "qsa39.raw-qkv"
                   for sites in baseline["score_window"]["51"]["different_qsa39_successor_boundaries"].values())):
        raise ValueError("Block 39 packed replay requires the graded native QSA operands")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"qsa39-successor-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, expected in ((0, {"solo": [], "grouped": [1107]}), (1, {"solo": [4171], "grouped": []})):
        cell = report["packed"][str(rank)]
        payload = cell["payload"]
        name = f"qsa39-packed-position-51-rank-{rank}.bf16"
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Block 39 packed certificate changed scope or coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != 9216 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 39 packed reference is corrupt")
        staged[name] = raw
        marker = f"qsa39-successor-r{rank}-causal"
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=39, successor=True)\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            for scope in ("qsa39-successor-r0", "qsa39-successor-r1"):
                qkv = intervene_panel_gdn2_producer(hidden_states, self.qkv_proj.weight, qkv, layer=scope)
            observe_target_layer("qsa39.successor_packed_effective", qkv)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-qsa31-successor"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or report["position"] != 51 or baseline["run"] != old.name
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or not baseline["qsa31_successor_frozen"] or set(report["packed"]) != {"0", "1"}
            or any(sites[0] != "qsa31.raw-qkv"
                   for sites in baseline["score_window"]["51"]["different_qsa31_successor_boundaries"].values())):
        raise ValueError("Block 31 packed replay requires the graded native QSA operands")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"qsa31-successor-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, expected in ((0, {"solo": [], "grouped": [116, 1272]}), (1, {"solo": [], "grouped": [2055, 3274]})):
        cell = report["packed"][str(rank)]
        payload = cell["payload"]
        name = f"qsa31-packed-position-51-rank-{rank}.bf16"
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Block 31 packed certificate changed scope or coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != 9216 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 31 packed reference is corrupt")
        staged[name] = raw
        marker = f"qsa31-successor-r{rank}-causal"
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '            observe_target_layer("qsa31.effective_qkv_causal", qkv)\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            for scope in ("qsa31-successor-r0", "qsa31-successor-r1"):
                qkv = intervene_panel_gdn2_producer(hidden_states, self.qkv_proj.weight, qkv, layer=scope)
            observe_target_layer("qsa31.successor_packed_effective", qkv)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-qsa31-packed"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or report["position"] != 50 or baseline["run"] != old.name
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or set(report["packed"]) != {"0", "1"}
            or any(sites[0] != "qsa31.raw-qkv"
                   for sites in baseline["score_window"]["50"]["different_qsa31_operator_boundaries"].values())):
        raise ValueError("Block 31 packed replay requires the graded native QSA operands")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    staged = {"qsa31-packed-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, expected in ((0, {"solo": [], "grouped": [101]}), (1, {"solo": [3735], "grouped": []})):
        cell = report["packed"][str(rank)]
        payload = cell["payload"]
        name = f"qsa31-packed-position-50-rank-{rank}.bf16"
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Block 31 packed certificate changed scope or coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != 9216 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 31 packed reference is corrupt")
        staged[name] = raw
        marker = f"qsa31-packed-r{rank}-causal"
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = new / "observer/forced-mode" / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=31)\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            for scope in ("qsa31-packed-r0", "qsa31-packed-r1"):
                qkv = intervene_panel_gdn2_producer(hidden_states, self.qkv_proj.weight, qkv, layer=scope)
            observe_target_layer("qsa31.effective_qkv_causal", qkv)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-qsa35-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["qsa31_grouped_receipts"]) != 4
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or any(sites[0] != "exit.35" for sites in baseline["score_window"]["50"]["different_boundaries"].values())):
        raise ValueError("Block 35 QSA capture requires the graded Block 31 replay")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-qsa35-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        observe_qsa("raw-qkv", qkv)\n'
    edit("target/qsa.py", anchor, anchor + """        if ".layers.35." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa15_packed

            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=35)
""")
    anchor = '                    if tail_layer == 35:\n                        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_qsa35_output\n'
    edit("target/linear.py", anchor, anchor + """                        from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

                        capture_panel_frontier_output(35, input_parallel, self.weight, output_parallel, position=50)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-qsa31-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or set(baseline["shared30_receipts"]) != {"solo", "grouped"}
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or any(sites[0] != "exit.31" for sites in baseline["score_window"]["50"]["different_boundaries"].values())):
        raise ValueError("Block 31 QSA capture requires the graded Block 30 replay")
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    marker = new / "observer/forced-mode/first-decode-panel-qsa31-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '                "raw-qkv", "effective-qkv", "projection-output", "attention-result", "projection-input",\n'
    edit("target/qsa.py", anchor, anchor.replace('"raw-qkv"', '"input", "raw-qkv"'))
    anchor = '            capture_first_decode_qkv(hidden_states, self.qkv_proj.weight, qkv, part="qsa31")\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa15_packed

            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=31)
""")
    anchor = '            observe_target_layer("qsa31.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output(31, input_parallel, self.weight, output_parallel, position=50)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-shared30-gate-up"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    certificate = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (certificate["run"] != old.name or baseline["run"] != old.name or certificate["position"] != 50
            or not baseline["moe30_operators_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Shared Block 30 replay requires the graded split MoE panel")
    cell = certificate["shared"]["gate-up"]["0"]
    payload = cell["payload"]
    name = "shared30-gate-up-position-50-rank-0.bf16"
    if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
            or cell["stock_vs_reference_indices"] != {"solo": [355], "grouped": []}):
        raise ValueError("Shared Block 30 certificate changed coordinates or operands")
    raw = (reference / name).read_bytes()
    if len(raw) != 1024 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
        raise ValueError("Shared Block 30 reference payload changed")
    for filename, data in (
        (name, raw), ("shared30-gate-up-causal-baseline.json", json.dumps(baseline["focal_logit_sha256"]).encode()),
        ("shared30-gate-up-causal-certificate.json", json.dumps(cell).encode()),
        ("first-decode-panel-shared30-gate-up-causal", b""),
    ):
        item = evidence / filename
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                    capture_panel_shared5_projection(inputs[0], module.weight, value, layer=30, kind=kind)\n'
    edit("target/qwen4-model.py", anchor, anchor + """                    if kind == "gate-up":
                        from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                        effective = intervene_panel_gdn2_producer(inputs[0], module.weight, value, layer="shared30")
                        observe_target_layer("mlp30.shared_gate_up_effective", effective)
                        return (effective, *output[1:]) if isinstance(output, tuple) else effective
""")
elif sys.argv[3:4] == ["--apply-grouped-window-shared28-gate-up"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    certificate = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (certificate["run"] != old.name or baseline["run"] != old.name or certificate["position"] != 50
            or not baseline["moe28_operators_frozen"] or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Shared Block 28 replay requires the graded split MoE panel")
    cell = certificate["shared"]["gate-up"]["1"]
    payload = cell["payload"]
    name = "shared28-gate-up-position-50-rank-1.bf16"
    if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
            or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [191]}):
        raise ValueError("Shared Block 28 certificate changed coordinates or operands")
    raw = (reference / name).read_bytes()
    if len(raw) != 1024 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
        raise ValueError("Shared Block 28 reference payload changed")
    for filename, data in (
        (name, raw), ("shared28-gate-up-causal-baseline.json", json.dumps(baseline["focal_logit_sha256"]).encode()),
        ("shared28-gate-up-causal-certificate.json", json.dumps(cell).encode()),
        ("first-decode-panel-shared28-gate-up-causal", b""),
    ):
        item = evidence / filename
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                        capture_panel_shared5_projection(inputs[0], module.weight, value, layer=28, kind=kind)\n'
    edit("target/qwen4-model.py", anchor, anchor + """                        if kind == "gate-up":
                            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                            effective = intervene_panel_gdn2_producer(inputs[0], module.weight, value, layer="shared28")
                            observe_target_layer("mlp28.shared_gate_up_effective", effective)
                            return (effective, *output[1:]) if isinstance(output, tuple) else effective
""")
elif sys.argv[3:4] == ["--trace-grouped-window-moe28-operators"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["gdn21_recurrence_frozen"]
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("MoE operator capture requires the graded recurrent bracket")
    marker = new / "observer/forced-mode/first-decode-panel-moe28-operators.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '            observe_target_layer("mlp5.routed_output", fused_output)\n'
    target = '        if self.layer_name.endswith(".layers.5.mlp.experts"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n' + anchor
    edit("target/moe_runner.py", target, """        if self.layer_name.endswith(".layers.28.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp28.routed_output", fused_output)
""" + target)
    anchor = """                self.shared_expert.register_forward_hook(
                    lambda _module, _inputs, output: observe_target_layer("mlp28.shared_output", output)
                )
"""
    edit("target/qwen4-model.py", anchor, anchor + """
                def observe_shared_projection(kind, site):
                    def capture(module, inputs, output):
                        from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                        value = output[0] if isinstance(output, tuple) else output
                        observe_target_layer(site, value)
                        if kind == "down":
                            observe_target_layer("mlp28.shared_down_input", inputs[0])
                        capture_panel_shared5_projection(inputs[0], module.weight, value, layer=28, kind=kind)

                    return capture

                self.shared_expert.gate_up_proj.register_forward_hook(
                    observe_shared_projection("gate-up", "mlp28.shared_gate_up"),
                )
                self.shared_expert.down_proj.register_forward_hook(
                    observe_shared_projection("down", "mlp28.shared_down"),
                )
                self.shared_expert.expert_gate.register_forward_hook(
                    lambda _module, _inputs, output: observe_target_layer(
                        "mlp28.shared_gate", output[0] if isinstance(output, tuple) else output,
                    ),
                )
""")
elif sys.argv[3:4] == ["--trace-grouped-window-gdn21-recurrence"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["gdn28_receipts"]) != 2
            or len(baseline["gdn21_entry_state"]) != 2
            or baseline["peer_full_logit_rows_exact"] != 16 or not baseline["stock_bracket_exact"]):
        raise ValueError("Block 21 recurrence capture requires the graded Block 28 replay")
    marker = new / "observer/forced-mode/first-decode-panel-gdn21-recurrence.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        if prefix.endswith(".layers.26.mlp"):\n'
    edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.28.mlp"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def observe_gate(_module, _inputs, output):
                observe_target_layer("mlp28.router_logits", output[0] if isinstance(output, tuple) else output)

            def observe_experts(_module, _inputs, kwargs, output):
                observe_target_layer("mlp28.experts_input", kwargs["hidden_states"])
                observe_target_layer("mlp28.experts_output", output)

            self.gate.register_forward_hook(observe_gate)
            self.experts.register_forward_hook(observe_experts, with_kwargs=True)
            if self.shared_expert is not None:
                self.shared_expert.register_forward_hook(
                    lambda _module, _inputs, output: observe_target_layer("mlp28.shared_output", output)
                )
"""+anchor)
    anchor = '            observe_target_layer("layer28.mlp_result", mlp_out)\n'
    edit("target/qwen4-model.py", anchor, anchor + '            observe_target_layer("mlp28.input", block_input)\n')
elif sys.argv[3:4] == ["--apply-grouped-window-gdn28-output"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or len(baseline["gdn21_entry_state"]) != 2
            or baseline["peer_full_logit_rows_exact"] != 16 or not baseline["stock_bracket_exact"]):
        raise ValueError("Block 28 projection replay requires the graded frozen operands and state")
    output, = report["results"]
    cell = output["ranks"]["1"]
    payload = cell["payload"]
    name = "post-packed-out-layer-28-position-50-rank-1.bf16"
    if ((output["layer"], output["position"]) != (28, 50)
            or not all(output["reduced_equals_rounded_stock_sum"].values())
            or not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
            or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [2038]}):
        raise ValueError("Block 28 output certificate changed geometry, TP reduction or coordinates")
    raw = (reference / name).read_bytes()
    if len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
        raise ValueError("Block 28 output reference is corrupt")
    for name, data in (
        (name, raw), ("gdn28-out-causal-baseline.json", json.dumps(baseline["focal_logit_sha256"]).encode()),
        ("gdn28-out-causal-certificate.json", json.dumps(cell).encode()), ("first-decode-panel-gdn28-out-causal", b""),
    ):
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '                capture_panel_frontier_output(28, input_parallel, self.weight, output_parallel, position=50)\n'
    edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer="gdn28-out",
                )
                observe_target_layer("gdn28.effective_out_causal", output_parallel)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-gdn21-gdn28"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["later_projection_receipts"]) != 6
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Block 21 and 28 trace requires the graded three-site replay")
    marker = new / "observer/forced-mode/first-decode-panel-gdn21-gdn28.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = "            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            if self.prefix.endswith(".layers.28.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import observe_decode_panel

                observe_decode_panel("gdn28.qkvz_raw", projected_states_qkvz)
""")
    anchor = '            observe_target_layer("gdn28.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output(28, input_parallel, self.weight, output_parallel, position=50)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-qsa27-gdn21"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or not baseline["later_projections_frozen"]
            or baseline["peer_full_logit_rows_exact"] != 16 or not baseline["stock_bracket_exact"]):
        raise ValueError("Block 21 and 27 replay requires the graded frozen operands")
    output, = (row for row in report["results"] if (row["layer"], row["position"]) == (27, 50))
    if not all(output["reduced_equals_rounded_stock_sum"].values()):
        raise ValueError("Block 27 output certificate changed its observed TP reduction")
    gdn = report["packed_gdn21"]["0"]
    staged = {"later-projections-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for marker, cell, name, size, expected in (
        ("qsa27-packed-next-causal", report["packed_qsa27"]["1"], "qsa27-packed-position-50-rank-1.bf16", 9216,
         {"solo": [519], "grouped": [4240]}),
        ("qsa27-out-next-causal", output["ranks"]["0"], "post-packed-out-layer-27-position-50-rank-0.bf16", 4096,
         {"solo": [987, 1022], "grouped": [1022]}),
        ("gdn21-packed-next-causal", dict(gdn["positions"]["51"], weight_sha256=gdn["weight_sha256"]),
         "gdn-qkvz-layer-21-position-51-rank-0.bf16", 12288, {"solo": [], "grouped": [7]}),
    ):
        payload = cell["payload"]
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Block 21 or 27 certificate changed scope or coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 21 or 27 projection payload is corrupt")
        staged[name] = raw
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=27)\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            qkv = intervene_panel_gdn2_producer(hidden_states, self.qkv_proj.weight, qkv, layer="qsa27-packed")
            observe_target_layer("qsa27.effective_qkv_causal", qkv)
""")
    anchor = '                capture_panel_frontier_output(27, input_parallel, self.weight, output_parallel, position=50)\n'
    edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer="qsa27-out",
                )
                observe_target_layer("qsa27.effective_out_causal", output_parallel)
""")
    anchor = '                observe_qkvz("gdn21.qkvz_raw", projected_states_qkvz)\n'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                projected_states_qkvz = intervene_panel_gdn2_producer(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer="gdn21-packed",
                )
                observe_qkvz("gdn21.effective_qkvz_causal", projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-qsa27-gdn21"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["gdn6_recurrence_frozen"]
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Later projection capture requires the graded recurrent packet")
    marker = new / "observer/forced-mode/first-decode-panel-qsa27-gdn21.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        observe_qsa("raw-qkv", qkv)\n'
    edit("target/qsa.py", anchor, anchor + """        if ".layers.27." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa15_packed

            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=27)
""")
    for layer, position, site in ((27, 50, "qsa27"), (21, 51, "gdn21")):
        anchor = f'            observe_target_layer("{site}.out_local", output_parallel)\n'
        edit("target/linear.py", anchor, anchor + f"""            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output({layer}, input_parallel, self.weight, output_parallel, position={position})
""")
elif sys.argv[3:4] == ["--trace-grouped-window-gdn6-recurrence"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16 or len(baseline["successor_projection_receipts"]) != 8
            or len(baseline["gdn6_entry_state"]) != 2):
        raise ValueError("Recurrent capture requires the graded successor projection replay")
    marker = new / "observer/forced-mode/first-decode-panel-gdn6-recurrence.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = """        if spec_sequence_masks is not None:
            core_attn_out_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
"""
    edit("target/qwen_gdn_linear_attn.py", anchor, """        if spec_sequence_masks is not None:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_gdn6_recurrence

            core_attn_out_spec, last_recurrent_state = (
                capture_panel_gdn6_recurrence(fused_sigmoid_gating_delta_rule_update, self,
""")
elif sys.argv[3:4] == ["--apply-grouped-window-successor-projections"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or not baseline["successor_operands_frozen"]
            or baseline["peer_full_logit_rows_exact"] != 16 or not baseline["stock_bracket_exact"]):
        raise ValueError("Successor projection replay requires the graded frozen operands")
    output, = report["results"]
    if ((output["layer"], output["position"]) != (19, 51)
            or not all(output["reduced_equals_rounded_stock_sum"].values())):
        raise ValueError("Block 19 output certificate changed its authenticated TP reduction")
    staged = {"successor-projections-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for marker, cell, name, size, expected in (
        ("qsa19-packed-next-causal", report["packed_qsa19"]["1"], "qsa19-packed-position-51-rank-1.bf16", 9216,
         {"solo": [], "grouped": [2711, 3067, 3243]}),
        ("qsa19-out-next-causal", output["ranks"]["0"], "post-packed-out-layer-19-position-51-rank-0.bf16", 4096,
         {"solo": [], "grouped": [1419, 1554]}),
        ("gdn25-packed-rank0-causal", dict(report["packed_gdn25"]["0"]["positions"]["50"],
              weight_sha256=report["packed_gdn25"]["0"]["weight_sha256"]),
         "gdn-qkvz-layer-25-position-50-rank-0.bf16", 12288, {"solo": [2478, 4892], "grouped": [2478]}),
        ("gdn25-packed-rank1-causal", dict(report["packed_gdn25"]["1"]["positions"]["50"],
              weight_sha256=report["packed_gdn25"]["1"]["weight_sha256"]),
         "gdn-qkvz-layer-25-position-50-rank-1.bf16", 12288, {"solo": [5665], "grouped": [3813]}),
    ):
        payload = cell["payload"]
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Successor certificate changed its certified row or coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Successor projection payload is corrupt")
        staged[name] = raw
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-{marker}"] = b""
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=19)\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            qkv = intervene_panel_gdn2_producer(hidden_states, self.qkv_proj.weight, qkv, layer="qsa19-packed")
            observe_target_layer("qsa19.effective_qkv_causal", qkv)
""")
    anchor = '                capture_panel_frontier_output(19, input_parallel, self.weight, output_parallel, position=51)\n'
    edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer="qsa19-out",
                )
                observe_target_layer("qsa19.effective_out_causal", output_parallel)
""")
    anchor = '                observe_decode_panel("gdn25.qkvz_raw", projected_states_qkvz)\n'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                for rank in (0, 1):
                    projected_states_qkvz = intervene_panel_gdn2_producer(
                        hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=f"gdn25-rank{rank}",
                    )
                observe_decode_panel("gdn25.effective_qkvz_causal", projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-successor-operands"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or any(not all(cell["comparisons"].values()) for cell in baseline["gdn6_entry_state"].values())
            or len(baseline["gdn6_entry_state"]) != 2):
        raise ValueError("Successor operands require the graded native state capture")
    marker = new / "observer/forced-mode/first-decode-panel-successor-operands.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = '        observe_qsa("raw-qkv", qkv)\n'
    edit("target/qsa.py", anchor, anchor + """        if ".layers.19." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa15_packed

            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=19)
""")
    anchor = '            observe_target_layer("qsa19.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output(19, input_parallel, self.weight, output_parallel, position=51)
""")
    anchor = '            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            if self.prefix.endswith(".layers.25.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import observe_decode_panel

                observe_decode_panel("gdn25.qkvz_raw", projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-successor-state"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or len(baseline["qsa23_receipts"]) != 4
            or baseline["peer_full_logit_rows_exact"] != 16 or not baseline["stock_bracket_exact"]):
        raise ValueError("Successor state trace requires the verified three-site replay")
    marker = new / "observer/forced-mode/first-decode-panel-successor-state.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-grouped-window-qsa23-gdn6"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name or not baseline["qsa23_gdn6_frozen"]
            or baseline["peer_full_logit_rows_exact"] != 16 or not baseline["stock_bracket_exact"]):
        raise ValueError("Replay requires the graded QSA23 and GDN6 capture")
    staged = {"qsa23-gdn6-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}

    def stage_row(name, digest, size):
        raw = (reference / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Certified projection payload changed")
        staged[name] = raw

    output, = report["results"]
    if ((output["layer"], output["position"]) != (23, 50)
            or not all(output["reduced_equals_rounded_stock_sum"].values())):
        raise ValueError("Block 23 output certificate changed position or reduction")
    for marker, cell, name, size, expected in (
        ("qsa23-packed-causal", report["packed_qsa23"]["1"], "qsa23-packed-position-50-rank-1.bf16", 9216,
         {"solo": [1082], "grouped": [1082, 3753, 4183]}),
        ("qsa23-out-causal", output["ranks"]["0"], "post-packed-out-layer-23-position-50-rank-0.bf16", 4096,
         {"solo": [], "grouped": [969]}),
    ):
        payload = cell["payload"]
        if (not cell["input_exact"] or cell["reference_different_words"] or payload["name"] != name
                or cell["stock_vs_reference_indices"] != expected):
            raise ValueError("Block 23 certificate changed inputs or exact coordinates")
        stage_row(name, payload["reference_sha256"], size)
        staged[f"first-decode-panel-{marker}"] = b""
        staged[f"{marker}-certificate.json"] = json.dumps(cell).encode()
    packed = evidence / "gdn-packed-causal-certificate.json"
    combined = json.loads(packed.read_bytes())
    for rank, expected in ((0, ([590, 1756], [3231])), (1, ([4022], [4022]))):
        cell = report["packed_gdn6"][str(rank)]
        row, = cell["causal_rows"]
        name = f"gdn-qkv-layer-6-position-52-rank-{rank}.bf16"
        if ((row["position"], row["payload"]) != (52, name)
                or tuple(row["arms"][arm]["coordinates"] for arm in ("solo", "grouped")) != expected):
            raise ValueError("Block 6 certificate changed the guarded row")
        stage_row(name, row["reference_sha256"], 8192)
        combined["results"].append(dict(layer=6, rank=rank, weight_sha256=cell["weight_sha256"], causal_rows=[row]))
    packed.write_text(json.dumps(combined))
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=23)\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            qkv = intervene_panel_gdn2_producer(hidden_states, self.qkv_proj.weight, qkv, layer="qsa23-packed")
            observe_target_layer("qsa23.effective_qkv_causal", qkv)
""")
    anchor = '                capture_panel_frontier_output(23, input_parallel, self.weight, output_parallel, position=50)\n'
    edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer="qsa23-out",
                )
                observe_target_layer("qsa23.effective_out_causal", output_parallel)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-qsa23-gdn6-operands"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16
            or len(baseline["gdn17_out_receipts"]) != 4):
        raise ValueError("QSA23 and GDN6 trace requires the graded Block 17 output replay")
    marker = new / "observer/forced-mode/first-decode-panel-qsa23-gdn6-operands.json"
    with marker.open("x") as stream:
        json.dump(baseline["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = "        observe_qsa(\"raw-qkv\", qkv)\n"
    edit("target/qsa.py", anchor, anchor + """        if ".layers.23." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa15_packed

            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv, layer=23)
""")
    anchor = '            observe_target_layer("qsa23.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output(23, input_parallel, self.weight, output_parallel, position=50)
""")
    anchor = "            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            if self.prefix.endswith(".layers.6.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import observe_decode_panel

                observe_decode_panel("gdn6.qkvz_raw", projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn17-output"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    certificate = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (certificate["run"] != old.name or baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16
            or not all("different_successor_output_boundaries" in baseline["score_window"][str(pos)]
                       for pos in (50, 51, 52))):
        raise ValueError("Block 17 output replay requires the graded successor capture")
    result, = certificate["results"]
    if ((result["layer"], result["position"]) != (17, 51)
            or not all(result["reduced_equals_rounded_stock_sum"].values())):
        raise ValueError("Block 17 output certificate changed scope or TP reduction")
    staged = {"gdn17-out-pos51-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, expected in ((0, {"solo": [], "grouped": [721, 1078, 1257]}),
                           (1, {"solo": [904, 1648], "grouped": []})):
        cell = result["ranks"][str(rank)]
        payload = cell["payload"]
        name = f"post-packed-out-layer-17-position-51-rank-{rank}.bf16"
        if (not cell["input_exact"] or cell["reference_different_words"]
                or cell["stock_vs_reference_indices"] != expected or payload["name"] != name):
            raise ValueError("Block 17 output certificate changed its certified coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]:
            raise ValueError("Block 17 output payload is corrupt")
        staged[name] = raw
        staged[f"gdn17-out-pos51-rank{rank}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-gdn17-out-pos51-rank{rank}"] = b""
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = """                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer=17,
                )
"""
    edit("target/linear.py", anchor, anchor + """                for rank in (0, 1):
                    output_parallel = intervene_panel_gdn2_producer(
                        input_parallel, self.weight, output_parallel, layer=f"gdn17-out-rank{rank}",
                    )
                observe_target_layer("gdn17.out_pos51_effective", output_parallel)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-successor-outputs"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(grade.read_bytes())
    if (report["run"] != old.name or not report["stock_bracket_exact"] or report["peer_full_logit_rows_exact"] != 16
            or not (new / "observer/forced-mode/gdn17-pos51-causal-baseline.json").is_file()):
        raise ValueError("Successor trace requires the graded Block 17 causal replay")
    marker = new / "observer/forced-mode/first-decode-panel-successor-outputs.json"
    with marker.open("x") as stream:
        json.dump(report["focal_logit_sha256"], stream)
    records.append(marker)
    anchor = "                capture_panel_frontier_output(17, input_parallel, self.weight, output_parallel)\n"
    edit("target/linear.py", anchor, anchor + """                capture_panel_frontier_output(
                    17, input_parallel, self.weight, output_parallel, position=51,
                )
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn17-pos51"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (baseline["run"] != old.name or not baseline["stock_bracket_exact"]
            or baseline["peer_full_logit_rows_exact"] != 16
            or set(baseline["shared5_causal_receipts"]) != {"solo", "grouped"}
            or report["position"] != 51):
        raise ValueError("Block 17 replay requires the certified position and graded predecessor")
    packed = evidence / "gdn-packed-causal-certificate.json"
    combined = json.loads(packed.read_bytes())
    staged = {"gdn17-pos51-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}
    for rank, expected in ((0, ([747], [])), (1, ([], [23]))):
        cell = report["ranks"][str(rank)]
        target, = (row for row in combined["results"] if (row["layer"], row["rank"]) == (17, rank))
        row, = cell["causal_rows"]
        name = f"gdn-qkv-layer-17-position-51-rank-{rank}.bf16"
        if (target["weight_sha256"] != cell["weight_sha256"] or row["position"] != 51
                or row["payload"] != name or any(prior["position"] >= 51 for prior in target["causal_rows"])
                or tuple(row["arms"][arm]["coordinates"] for arm in ("solo", "grouped")) != expected):
            raise ValueError("Block 17 replay changes the certified row, rank or coordinates")
        raw = (reference / name).read_bytes()
        if len(raw) != 8192 or hashlib.sha256(raw).hexdigest() != row["reference_sha256"]:
            raise ValueError("Block 17 payload is corrupt")
        staged[name] = raw
        target["causal_rows"].append(row)
    packed.write_text(json.dumps(combined))
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
elif sys.argv[3:4] == ["--apply-grouped-window-shared5-gdn20"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or set(baseline["qsa15_packed_causal_receipts"]) != {"solo", "grouped"}):
        raise ValueError("Shared and Block 20 causal replay requires the graded capture")
    shared = report["shared5"]["1"]
    if (not shared["input_exact"] or shared["reference_different_words"]
            or shared["stock_vs_reference_indices"] != {"solo": [], "grouped": [354]}):
        raise ValueError("Block 5 shared gate-up certificate changed")
    staged = {"first-decode-panel-shared5-gate-up-causal": b"",
              "first-decode-panel-gdn20-packed-causal": b"",
              "shared5-gate-up-causal-certificate.json": json.dumps(shared).encode(),
              "shared5-gdn20-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}

    def stage_row(name, digest, size):
        raw = (reference / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Causal reference payload changed")
        staged[name] = raw

    payload = shared["payload"]
    if payload["name"] != "shared5-gate-up-position-52-rank-1.bf16":
        raise ValueError("Shared gate-up payload changed position or rank")
    stage_row(payload["name"], payload["reference_sha256"], 1024)
    packed = evidence / "gdn-packed-causal-certificate.json"
    combined = json.loads(packed.read_bytes())
    for rank in (0, 1):
        cell = report["packed_gdn20"][str(rank)]
        rows = cell["causal_rows"]
        actual = [(row["position"], row["arms"]["solo"]["coordinates"],
                   row["arms"]["grouped"]["coordinates"]) for row in rows]
        if actual != ([(50, [], [228, 754])] if rank == 1 else []):
            raise ValueError("Block 20 packed certificate changed its exact coordinates")
        for row in rows:
            name = "gdn-qkv-layer-20-position-50-rank-1.bf16"
            if row["payload"] != name:
                raise ValueError("Block 20 payload changed position or rank")
            stage_row(name, row["reference_sha256"], 8192)
        combined["results"].append(dict(layer=20, rank=rank, weight_sha256=cell["weight_sha256"], causal_rows=rows))
    packed.write_text(json.dumps(combined))
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = "                        capture_panel_shared5_projection(inputs[0], module.weight, value)\n"
    edit("target/qwen4-model.py", anchor, anchor + """                        from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                        effective = intervene_panel_gdn2_producer(inputs[0], module.weight, value, layer="shared5")
                        observe_target_layer("shared5.gate_up_effective", effective)
                        return (effective, *output[1:]) if isinstance(output, tuple) else effective
""")
elif sys.argv[3:4] == ["--trace-grouped-window-shared5-gdn20"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(grade.read_bytes())
    if (report["run"] != old.name or len(report["packed_causal_receipts"]) != 16
            or not report["stock_bracket_exact"] or report["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Shared and GDN trace requires the graded packed follow-up")
    marker = new / "observer/forced-mode/first-decode-panel-shared5-gdn20.json"
    with marker.open("x") as stream:
        json.dump({key: report[key] for key in ("focal_logit_sha256", "score_window")}, stream)
    records.append(marker)
    anchor = '                    observe_target_layer(site, output[0] if isinstance(output, tuple) else output)\n'
    edit("target/qwen4-model.py", '            def shared5_stage(site):\n                def capture(_module, _inputs, output):\n' + anchor,
         """            def shared5_stage(site):
                def capture(module, inputs, output):
                    value = output[0] if isinstance(output, tuple) else output
                    observe_target_layer(site, value)
                    if site == "shared5.gate_up":
                        from qwen_r9700_lab.qwen4_forced_worker import capture_panel_shared5_projection

                        capture_panel_shared5_projection(inputs[0], module.weight, value)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-packed-followup"] and len(sys.argv) == 8:
    worker, qsa_ref, gdn_ref, grade = map(Path, sys.argv[4:8])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    qsa = json.loads((qsa_ref / "certificate.json").read_bytes())["packed_qsa15"]["1"]
    gdn = json.loads((gdn_ref / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (gdn["run"] != old.name or baseline["run"] != old.name
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16
            or qsa["stock_vs_reference_indices"] != {"solo": [], "grouped": [3250]}):
        raise ValueError("Packed follow-up does not match the two certified witnesses")
    staged = {"first-decode-panel-qsa15-packed-causal": b"",
              "qsa15-packed-causal-certificate.json": json.dumps(qsa).encode(),
              "packed-followup-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode()}

    def add_payload(directory, name, digest, size):
        raw = (directory / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Packed follow-up payload changed")
        staged[name] = raw

    payload = qsa["payload"]
    if payload["name"] != "qsa15-packed-position-51-rank-1.bf16" or not qsa["input_exact"]:
        raise ValueError("Block 15 projection certificate changed its matched position")
    add_payload(qsa_ref, payload["name"], payload["reference_sha256"], 9216)
    packed = evidence / "gdn-packed-causal-certificate.json"
    combined = json.loads(packed.read_bytes())
    for rank in (0, 1):
        cell = gdn["packed_gdn18"][str(rank)]
        rows = cell["causal_rows"]
        expected = {50: [3768, 3947]} if rank == 0 else {}
        if {row["position"]: row["arms"]["grouped"]["coordinates"] for row in rows} != expected:
            raise ValueError("Block 18 certificate changed the focal coordinates")
        for row in rows:
            name = f'gdn-qkv-layer-18-position-{row["position"]}-rank-{rank}.bf16'
            if row["payload"] != name or row["arms"]["solo"]["coordinates"]:
                raise ValueError("Block 18 packed control changed")
            add_payload(gdn_ref, name, row["reference_sha256"], 8192)
        combined["results"].append(dict(layer=18, rank=rank, weight_sha256=cell["weight_sha256"], causal_rows=rows))
    packed.write_text(json.dumps(combined))
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '        observe_qsa("raw-qkv", qkv)\n'
    edit("target/qsa.py", anchor, anchor + """        if ".layers.15." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

            qkv = intervene_panel_gdn2_producer(hidden_states, self.qkv_proj.weight, qkv, layer="qsa15")
""")
    anchor = '        if prefix.endswith(".layers.15.mlp"):\n'
    edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.5.mlp") and self.shared_expert is not None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def shared5_stage(site):
                def capture(_module, _inputs, output):
                    observe_target_layer(site, output[0] if isinstance(output, tuple) else output)
                return capture

            self.shared_expert.gate_up_proj.register_forward_hook(shared5_stage("shared5.gate_up"))
            self.shared_expert.down_proj.register_forward_pre_hook(
                lambda _module, inputs: observe_target_layer("shared5.down_input", inputs[0])
            )
            self.shared_expert.down_proj.register_forward_hook(shared5_stage("shared5.down"))
            self.shared_expert.expert_gate.register_forward_hook(shared5_stage("shared5.gate"))

""" + anchor)
elif sys.argv[3:4] == ["--trace-grouped-window-moe5-gdn18"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(grade.read_bytes())
    if (report["run"] != old.name or len(report["packed_causal_receipts"]) != 12
            or not report["stock_bracket_exact"] or report["peer_full_logit_rows_exact"] != 16):
        raise ValueError("MoE and GDN trace requires the graded prior combined panel")
    marker = new / "observer/forced-mode/first-decode-panel-moe5-gdn18.json"
    with marker.open("x") as stream:
        json.dump({key: report[key] for key in ("focal_logit_sha256", "score_window")}, stream)
    records.append(marker)
    anchor = '        trace_successor_moe = self.layer_name.endswith(".layers.3.mlp.experts")\n'
    edit("target/moe_runner.py", anchor, """        trace_moe5 = self.layer_name.endswith(".layers.5.mlp.experts")
        if trace_moe5:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp5.routed_input", hidden_states)
            observe_target_layer("mlp5.router_logits", router_logits)
""" + anchor)
    anchor = '        if self.layer_name.endswith(".layers.15.mlp.experts"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n            observe_target_layer("mlp15.routed_before_combine", fused_output)'
    edit("target/moe_runner.py", anchor, """        if self.layer_name.endswith(".layers.5.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp5.routed_output", fused_output)
            if shared_output is not None:
                observe_target_layer("mlp5.shared_output", shared_output)

""" + anchor)
    anchor = "            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            if self.prefix.endswith(".layers.18.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer("gdn18.qkvz_stock", projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-combined-frontiers"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(grade.read_bytes())
    if (report["run"] != old.name or set(report["frontier_output_receipts"]) != {"3", "5", "15", "17"}
            or not report["stock_bracket_exact"] or report["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Combined frontier trace requires the graded residual intervention")
    marker = new / "observer/forced-mode/first-decode-panel-combined-frontiers.json"
    with marker.open("x") as stream:
        json.dump({key: report[key] for key in ("focal_logit_sha256", "score_window")}, stream)
    records.append(marker)
    anchor = "        qkv, _ = self.qkv_proj(hidden_states)\n"
    edit("target/qsa.py", anchor, anchor + """        if ".layers.15." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa15_packed

            capture_panel_qsa15_packed(hidden_states, self.qkv_proj.weight, qkv)
""")
    anchor = '            observe_target_layer("gdn18.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output(18, input_parallel, self.weight, output_parallel)
""")
    anchor = "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n"
    edit("target/qwen4-model.py", anchor, """        if self.layer_idx == 5:
            observe_target_layer("layer5.mlp_hc.residual_in", hidden_states)
            observe_target_layer("layer5.mlp_hc.injection_in", injection)
""" + anchor)
    anchor = '            observe_target_layer("layer5.mlp_input", block_input)\n'
    edit("target/qwen4-model.py", anchor, anchor + """            observe_target_layer("layer5.mlp_hc.residual_out", hidden_states)
            observe_target_layer("layer5.mlp_hc.injection_out", injection)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-residual-frontiers"] and len(sys.argv) == 7:
    worker, reference, grade = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    baseline = json.loads(grade.read_bytes())
    if (report["run"] != old.name or baseline["run"] != old.name
            or not baseline["stock_bracket_exact"] or baseline["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Residual replay requires a matching graded frontier and checkpoint certificate")
    staged = {
        "first-decode-panel-residual-causal": b"",
        "residual-causal-baseline.json": json.dumps(baseline["focal_logit_sha256"]).encode(),
    }

    def add_reference(name, expected_hash, size):
        raw = (reference / name).read_bytes()
        if size != len(raw) or hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError("Residual payload differs from its certified bytes")
        staged[name] = raw

    for layer, position, site, solo, grouped in (
        (5, 52, "gdn5", [1079], [729, 1079]), (15, 51, "qsa15", [], [303, 1003]),
    ):
        result, = (row for row in report["results"] if (row["layer"], row["position"]) == (layer, position))
        cell = result["ranks"]["0"]
        payload = cell["payload"]
        name = f"post-packed-out-layer-{layer}-position-{position}-rank-0.bf16"
        if (not cell["input_exact"] or cell["stock_vs_reference_indices"] != {"solo": solo, "grouped": grouped}
                or name != payload["name"] or not all(result["reduced_equals_rounded_stock_sum"].values())):
            raise ValueError("Residual output certificate changed its exact coordinates")
        add_reference(name, payload["reference_sha256"], 4096)
        staged[f"frontier-output-{layer}-certificate.json"] = json.dumps(cell).encode()
        staged[f"first-decode-panel-frontier-output-{layer}"] = b""
        anchor = f"                capture_panel_frontier_output({layer}, input_parallel, self.weight, output_parallel)\n"
        edit("target/linear.py", anchor, anchor + f"""                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer={layer},
                )
""")
    packed = evidence / "gdn-packed-causal-certificate.json"
    combined = json.loads(packed.read_bytes())
    for rank in (0, 1):
        cell = report["packed_gdn17"][str(rank)]
        rows = cell["causal_rows"]
        expected = {} if rank == 0 else {49: [2484], 50: [1726, 3007]}
        if {row["position"]: row["arms"]["grouped"]["coordinates"] for row in rows} != expected:
            raise ValueError("Block 17 packed certificate changed its exact coordinates")
        for row in rows:
            name = f'gdn-qkv-layer-17-position-{row["position"]}-rank-{rank}.bf16'
            if row["payload"] != name or row["arms"]["solo"]["coordinates"]:
                raise ValueError("Block 17 packed control is not the certified no-op")
            add_reference(name, row["reference_sha256"], 8192)
        combined["results"].append(dict(layer=17, rank=rank, weight_sha256=cell["weight_sha256"], causal_rows=rows))
    packed.write_text(json.dumps(combined))
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
elif sys.argv[3:4] == ["--trace-grouped-window-residual-frontiers"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(grade.read_bytes())
    if (report["run"] != old.name or set(report["frontier_output_receipts"]) != {"3", "17"}
            or not report["stock_bracket_exact"] or report["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Residual frontier trace requires the graded output interventions")
    marker = new / "observer/forced-mode/first-decode-panel-residual-frontiers.json"
    with marker.open("x") as stream:
        json.dump({key: report[key] for key in ("focal_logit_sha256", "score_window")}, stream)
    records.append(marker)
    for layer, site in ((5, "gdn5"), (15, "qsa15")):
        anchor = f'            observe_target_layer("{site}.out_local", output_parallel)\n'
        edit("target/linear.py", anchor, anchor + f"""            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output({layer}, input_parallel, self.weight, output_parallel)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-frontier-outputs"] and len(sys.argv) == 6:
    worker, reference = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    if report["run"] != old.name:
        raise ValueError("Output frontier certificate does not match the producer run")
    for layer, position, word in ((3, 52, 958), (17, 50, 1048)):
        result, = (row for row in report["results"] if (row["layer"], row["position"]) == (layer, position))
        cell = result["ranks"]["0"]
        payload = cell["payload"]
        name = f"post-packed-out-layer-{layer}-position-{position}-rank-0.bf16"
        raw = (reference / name).read_bytes()
        if (not cell["input_exact"] or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [word]}
                or payload["name"] != name or len(raw) != 4096
                or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]
                or not all(result["reduced_equals_rounded_stock_sum"].values())):
            raise ValueError("Output frontier certificate changed its one-word witness")
        for name, data in ((name, raw), (f"frontier-output-{layer}-certificate.json", json.dumps(cell).encode()),
                           (f"first-decode-panel-frontier-output-{layer}", b"")):
            item = evidence / name
            fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            records.append(item)
        anchor = f"                capture_panel_frontier_output({layer}, input_parallel, self.weight, output_parallel)\n"
        edit("target/linear.py", anchor, anchor + f"""                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(
                    input_parallel, self.weight, output_parallel, layer={layer},
                )
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn2-producer"] and len(sys.argv) == 6:
    worker, reference = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    result, = (row for row in report["results"] if (row["layer"], row["position"]) == (2, 51))
    cell = result["ranks"]["1"]
    payload = cell["payload"]
    name = "post-packed-out-layer-2-position-51-rank-1.bf16"
    raw = (reference / name).read_bytes()
    if (not cell["input_exact"] or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [878]}
            or payload["name"] != name or len(raw) != 4096
            or hashlib.sha256(raw).hexdigest() != payload["reference_sha256"]
            or not all(result["reduced_equals_rounded_stock_sum"].values())):
        raise ValueError("Block 2 producer certificate changed its established one-word witness")
    for name, data in ((name, raw), ("gdn2-producer-certificate.json", json.dumps(cell).encode()),
                       ("first-decode-panel-gdn2-producer", b"")):
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = "                capture_panel_frontier_output(2, input_parallel, self.weight, output_parallel)\n"
    edit("target/linear.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn2_producer

                output_parallel = intervene_panel_gdn2_producer(input_parallel, self.weight, output_parallel)
""")
elif sys.argv[3:4] == ["--capture-grouped-window-qsa-cache"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-qsa-cache"
    marker.touch(exist_ok=False)
    records.append(marker)
    anchor = """            output[:num_tokens],
        )
        return output


class Qwen4ExpQSAAttention"""
    edit("target/qsa.py", anchor, """            output[:num_tokens],
        )
        if ".layers.3." in layer.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa_read

            capture_panel_qsa_read(query[:num_tokens], key_cache, value_cache, logical_indices,
                                   attn_metadata.block_table, token_to_req, output[:num_tokens])
        return output


class Qwen4ExpQSAAttention""")
elif sys.argv[3:4] == ["--trace-grouped-window-post-packed"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(grade.read_bytes())
    if (report["run"] != old.name or len(report["packed_causal_receipts"]) != 8
            or not report["stock_bracket_exact"] or report["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Post-packed trace requires the graded joint intervention")
    marker = new / "observer/forced-mode/first-decode-panel-post-packed.json"
    with marker.open("x") as stream:
        json.dump({key: report[key] for key in ("focal_logit_sha256", "score_window")}, stream)
    records.append(marker)
    for layer, site in ((2, "gdn"), (3, "qsa"), (17, "gdn17")):
        anchor = f'            observe_target_layer("{site}.out_local", output_parallel)\n'
        edit("target/linear.py", anchor, anchor + f"""            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_frontier_output

            if self.bias is None:
                capture_panel_frontier_output({layer}, input_parallel, self.weight, output_parallel)
""")
elif sys.argv[3:4] == ["--apply-grouped-window-gdn-packed"] and len(sys.argv) == 6:
    worker, reference = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads((reference / "certificate.json").read_bytes())
    if (report["run"] != old.name or {(cell["layer"], cell["rank"]) for cell in report["results"]}
            != {(layer, rank) for layer in (2, 14) for rank in (0, 1)}):
        raise ValueError("GDN packed certificate does not identify both frozen layer pairs")
    staged = {"gdn-packed-causal-certificate.json": json.dumps(report).encode(),
              "first-decode-panel-gdn-packed-causal": b""}
    for cell in report["results"]:
        matched = {row["position"] for row in cell["rows"] if row["matched_input"]}
        for row in cell["causal_rows"]:
            name = f'gdn-qkv-layer-{cell["layer"]}-position-{row["position"]}-rank-{cell["rank"]}.bf16'
            if row["payload"] != name or row["position"] not in matched or name in staged:
                raise ValueError("GDN packed certificate selected an unbound row")
            raw = (reference / name).read_bytes()
            if len(raw) != 8192 or hashlib.sha256(raw).hexdigest() != row["reference_sha256"]:
                raise ValueError("GDN packed payload did not match the certificate")
            staged[name] = raw
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = "            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)\n"
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_gdn_qkv

            projected_states_qkvz = intervene_panel_gdn_qkv(
                self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
            )
""")
elif sys.argv[3:4] == ["--capture-grouped-window-gdn-packed"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-gdn-packed-operands"
    marker.touch(exist_ok=False)
    records.append(marker)
    anchor = "            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)\n"
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_gdn_projection

            capture_panel_gdn_projection(self, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)
""")
elif sys.argv[3:4] == ["--capture-grouped-window-gdn-convolution"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-gdn-conv-operands"
    marker.touch(exist_ok=False)
    records.append(marker)
    anchor = "            mixed_qkv_spec = replay_gdn2_convolution(\n                causal_conv1d_update,"
    edit("target/qwen_gdn_linear_attn.py", anchor,
         """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_convolution

            mixed_qkv_spec = capture_panel_convolution(
                replay_gdn2_convolution, causal_conv1d_update,""")
elif sys.argv[3:4] == ["--trace-grouped-window-gdn14-state"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-gdn14-state"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-grouped-window-gdn-family"] and len(sys.argv) == 6:
    worker, grade = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(grade.read_bytes())
    if (report["run"] != old.name or not report["qsa7_causal_receipts"]
            or not report["stock_bracket_exact"] or report["peer_full_logit_rows_exact"] != 16):
        raise ValueError("GDN family trace requires a graded, frozen QSA7 causal panel")
    marker = new / "observer/forced-mode/first-decode-panel-gdn-family.json"
    with marker.open("x") as stream:
        json.dump({key: report[key] for key in ("focal_logit_sha256", "score_window")}, stream)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-grouped-window-qsa7-local"] and len(sys.argv) == 6:
    worker, reference = map(Path, sys.argv[4:6])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    certificate = (reference / "certificate.json").read_bytes()
    report = json.loads(certificate)
    if (report["run"] != old.name or report["position"] != 50
            or not all(report["native_reduction_matches_rounded_sum"].values())):
        raise ValueError("QSA7 certificate does not identify the guarded operand run")
    staged = {"qsa7-causal-certificate.json": certificate, "first-decode-panel-qsa7-causal": b""}
    for rank in (0, 1):
        name = f"qsa7-position-50-rank-{rank}.bf16"
        raw = (reference / name).read_bytes()
        cell = report["ranks"][str(rank)]
        if (len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != cell["reference_sha256"]
                or cell["stock_vs_reference_indices"] != {"solo": [], "grouped": [[1485], [810, 860]][rank]}):
            raise ValueError("Unexpected QSA7 witness coordinates or reference")
        staged[name] = raw
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
    anchor = '            observe_target_layer("qsa7.out_effective", output_parallel)'
    edit("target/linear.py", anchor, """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_qsa7_output

            if self.bias is None:
                output_parallel = intervene_panel_qsa7_output(input_parallel, self.weight, output_parallel)
""" + anchor)
elif sys.argv[3:4] == ["--capture-grouped-window-qsa7-local"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-qsa7-operands"
    marker.touch(exist_ok=False)
    records.append(marker)
    anchor = '            observe_target_layer("qsa7.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_qsa7_output

            if self.bias is None:
                capture_panel_qsa7_output(input_parallel, self.weight, output_parallel)
""")
elif sys.argv[3:4] == ["--trace-grouped-window-qsa7-local"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-qsa7-local"
    marker.touch(exist_ok=False)
    records.append(marker)
    anchor = '                capture_qsa_operands(7, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor,
         anchor + '\n            observe_target_layer("qsa7.out_effective", output_parallel)')
elif sys.argv[3:4] == ["--trace-grouped-window-qsa7"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-qsa7"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-grouped-window-ple"] and len(sys.argv) == 7:
    worker, certificate_file, payload_dir = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = "            capture_panel_ple_projection(embeddings, self.kv_proj.weight, kv)\n"
    edit("target/ple_layer.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_ple_kv

            kv = intervene_panel_ple_kv(kv)
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads(certificate_file.read_text())
    if report["run"] != old.name or not report["identical_focal_operands"]:
        raise ValueError("PLE certificate belongs to another operand panel")
    staged = {"ple-window-causal-certificate.json": certificate_file.read_bytes(),
              "first-decode-panel-ple-causal": b""}
    for rank in (0, 1):
        name = f"ple-stock-solo-rank-{rank}.raw"
        raw = (payload_dir / name).read_bytes()
        if len(raw) != 15 * 10240 * 2:
            raise ValueError("Invalid staged PLE reference span")
        for pos in range(49, 64):
            offset = (pos - 49) * 20480
            if hashlib.sha256(raw[offset:offset + 20480]).hexdigest() != (
                    report["ranks"][str(rank)]["positions"][str(pos)]["stock_sha256"]["solo"]):
                raise ValueError("Invalid staged PLE reference row")
        staged[name] = raw
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
elif sys.argv[3:4] == ["--capture-grouped-window-ple-head"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = '            observe_target_layer("ple1.packed_kv", kv)\n'
    edit("target/ple_layer.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_panel_ple_projection

            capture_panel_ple_projection(embeddings, self.kv_proj.weight, kv)
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    for name in ("first-decode-panel-prefill-head", "first-decode-panel-ple-operands"):
        marker = new / "observer/forced-mode" / name
        marker.touch(exist_ok=False)
        records.append(marker)
elif sys.argv[3:4] == ["--trace-grouped-score-window-early-carry-ple"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    observer = "gate/radiance_grouped_observer.py"
    edit(observer, "def captures_layer1_boundary():\n", """def captures_layer1_boundary():
    from qwen_r9700_lab.qwen4_forced_worker import captures_panel_early_carry_ple

    if captures_panel_early_carry_ple():
        return True
""")
    model = "target/qwen4-model.py"
    anchor = '        if self.layer_idx == 3:\n            observe_target_layer("layer3.mlp_result", mlp_out)\n'
    edit(model, anchor, """        if self.layer_idx == 1:
            observe_target_layer("layer1.mlp_result", mlp_out)
""" + anchor)
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-early-carry-ple"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-grouped-score-window-hc0"] and len(sys.argv) == 7:
    worker, certificate_file, payload_dir = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = '                capture_panel_hc0_projection("down", xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)\n'
    edit("target/hyperconnection.py", anchor, anchor + """                from qwen_r9700_lab.qwen4_forced_worker import intervene_panel_hc0_down

                down_and_injection = intervene_panel_hc0_down(
                    xn, self.input_mix_weight_down_block_inject.weight, down_and_injection,
                )
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads(certificate_file.read_text())
    if report["run"] != old.name:
        raise ValueError("Block 0 packed certificate belongs to another replay")
    staged = {"hc0-window-causal-certificate.json": certificate_file.read_bytes(),
              "first-decode-panel-hc0-causal": b""}
    for rank in (0, 1):
        name = f"hc0-down-exact-position-53-rank-{rank}.bf16"
        data = (payload_dir / name).read_bytes()
        cell = report["positions"]["53"][str(rank)]["down"]
        if len(data) != 544 or hashlib.sha256(data).hexdigest() != cell["reference_sha256"]["solo"]:
            raise ValueError("Block 0 packed reference failed staging authentication")
        staged[name] = data
    for name, data in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        records.append(item)
elif sys.argv[3:4] == ["--capture-grouped-score-window-hc0-operands"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    for part, key, inputs, weight, output in (
        ("down", "hc_packed", "xn", "self.input_mix_weight_down_block_inject.weight", "down_and_injection"),
        ("up", "hc_up", "lowrank", "self.input_mix_weight_up.weight", "gate"),
    ):
        indent = " " * (16 if part == "down" else 12)
        anchor = f'{indent}observe_target_layer("successor.layer0.{key}", {output})\n'
        edit("target/hyperconnection.py", anchor, anchor + f"""{indent}from qwen_r9700_lab.qwen4_forced_worker import capture_panel_hc0_projection

{indent}capture_panel_hc0_projection("{part}", {inputs}, {weight}, {output})
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-hc0-operands"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-grouped-score-window-hc0"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = """                observe_successor_hc_packed(xn, down_and_injection,
                                            self.input_mix_weight_down_block_inject.weight)
"""
    edit("target/hyperconnection.py", anchor, """                observe_target_layer("successor.layer0.hc_packed", down_and_injection)
""" + anchor)
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-hc0"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-grouped-score-window-gdn-state"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = '    """Snapshot one selected layer’s stock Triton reads for a recorded pure packet."""\n'
    edit("gate/radiance_grouped_observer.py", anchor, anchor + """    from qwen_r9700_lab.qwen4_forced_worker import observe_panel_gdn_state

    observe_panel_gdn_state(layer, metadata, conv, recurrent)
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-gdn-state"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-grouped-score-window-early-gdn"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    observer = "gate/radiance_grouped_observer.py"
    tail = '    """Fingerprint focal target decoder rows after the measured waves."""\n'
    edit(observer, tail, tail + """    from qwen_r9700_lab.qwen4_forced_worker import observe_decode_panel

    observe_decode_panel(site, tensor)
""")
    edit(observer, "def captures_layer2_boundary():\n", """def captures_layer2_boundary():
    from qwen_r9700_lab.qwen4_forced_worker import captures_panel_early_gdn

    if captures_panel_early_gdn():
        return True
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-early-gdn"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-grouped-score-window"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-panel-enabled"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-grouped-first-decode-head-stock-solo"] and len(sys.argv) == 7:
    worker, certificate, payload_dir = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = '        observe_first_decode("head.local", logits)\n'
    edit("target/logits_processor.py", anchor, anchor + """        from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_vocabulary

        logits = intervene_first_decode_vocabulary(hidden_states, logits)
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    evidence = new / "observer/forced-mode"
    report = json.loads(certificate.read_text())
    if report["run"] != old.name or report["position"] != 49 or not report["rank_assembly_matches_raw_logits"]:
        raise ValueError("Vocabulary stock solo certificate belongs to another replay")
    staged = {"head-stock-solo-certificate.json": certificate.read_bytes(),
              "first-decode-head-stock-solo-causal": b""}
    for rank in (0, 1):
        name = f"stock-solo-rank-{rank}.raw"
        raw = (payload_dir / name).read_bytes()
        if len(raw) != 248320 or hashlib.sha256(raw).hexdigest() != report["ranks"][str(rank)]["solo"]["stock_sha256"]:
            raise ValueError("Vocabulary stock-solo payload failed staging authentication")
        staged[name] = raw
    for name, content in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        records.append(item)
elif sys.argv[3:] == ["--capture-grouped-first-decode-head"]:
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-operands-enabled"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-first-decode-qsa31-stock-solo"] and len(sys.argv) == 7:
    worker, certificate_file, payload_dir = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = '            capture_first_decode_qkv(hidden_states, self.qkv_proj.weight, qkv, part="qsa31")\n'
    edit("target/qsa.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_output

            qkv = intervene_first_decode_output(hidden_states, self.qkv_proj.weight, qkv, layer=31)
""")
    evidence = new / "observer/forced-mode"
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(certificate_file.read_text())
    if report["run"] != old.name or report["position"] != 49:
        raise ValueError("Block 31 stock solo certificate belongs to another replay")
    staged = {"qsa31-causal-certificate.json": certificate_file.read_bytes(),
              "first-decode-qsa31-qkv-solo-causal": b""}
    for rank in (0, 1):
        name = f"qsa31-stock-solo-rank-{rank}.bf16"
        raw = (payload_dir / name).read_bytes()
        if len(raw) != 9216 or hashlib.sha256(raw).hexdigest() != report["ranks"][str(rank)]["stock_output_sha256"]["solo"]:
            raise ValueError("Block 31 stock solo payload failed staging authentication")
        staged[name] = raw
    for name, content in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        records.append(item)
elif sys.argv[3:4] == ["--capture-first-decode-qsa31"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    observer = "gate/radiance_grouped_observer.py"
    edit(observer, '"layer24.", "gdn24.")):', '"layer24.", "gdn24.", "layer31.", "qsa31.")):')
    edit(observer, "def captures_layer31_boundary():\n", """def captures_layer31_boundary():
    from qwen_r9700_lab.qwen4_forced_worker import captures_first_decode_block31

    if captures_first_decode_block31():
        return True
""")
    qsa = "target/qsa.py"
    anchor = '            observe_target_layer("qsa31.selected", selected)\n'
    edit(qsa, anchor, anchor + '            observe_target_layer("qsa31.main-query", query)\n')
    anchor = ('            if ".layers.31." in self.layer_name and stage in (\n'
              '                "raw-qkv", "attention-result", "projection-input",\n')
    edit(qsa, anchor, anchor.replace('"raw-qkv",', '"raw-qkv", "effective-qkv", "projection-output",'))
    anchor = '        observe_qsa("raw-qkv", qkv)\n'
    edit(qsa, anchor, anchor + """        if ".layers.31." in self.layer_name:
            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            capture_first_decode_qkv(hidden_states, self.qkv_proj.weight, qkv, part="qsa31")
""")
    anchor = '            observe_target_layer("qsa31.out_local", output_parallel)\n'
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            capture_first_decode_qkv(
                input_parallel, self.weight, output_parallel, output_width=2048, part="qsa31-out",
            )
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-qsa31-operands"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-first-decode-tail-carry"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    edit("target/qwen4-model.py", "            if layer_idx <= 24:\n", "            if layer_idx <= 31:\n")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-tail-carry-enabled"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-first-decode-block23-24"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    edit("gate/radiance_grouped_observer.py", '"layer22.", "gdn22.")):',
         '"layer22.", "gdn22.", "layer23.", "qsa23.", "layer24.", "gdn24.")):')
    edit("target/qwen4-model.py", "            if layer_idx <= 22:\n", "            if layer_idx <= 24:\n")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-block23-24-enabled"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-first-decode-gdn22-out"] and len(sys.argv) == 7:
    worker, certificate_file, payload_dir = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = ('            capture_first_decode_qkv(\n'
              '                input_parallel, self.weight, output_parallel, output_width=2048, part="gdn22-out",\n'
              '            )\n')
    edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_output

            output_parallel = intervene_first_decode_output(
                input_parallel, self.weight, output_parallel, layer=22, block22_output=True,
            )
""")
    evidence = new / "observer/forced-mode"
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(certificate_file.read_text())
    if report["run"] != old.name or report["position"] != 49:
        raise ValueError("Block 22 output certificate belongs to another replay")
    staged = {"gdn22-out-causal-certificate.json": certificate_file.read_bytes(),
              "first-decode-gdn22-out-causal": b""}
    for rank in (0, 1):
        name = f"gdn22-out-rank-{rank}.bf16"
        raw = (payload_dir / name).read_bytes()
        if len(raw) != 4096 or hashlib.sha256(raw).hexdigest() != report["ranks"][str(rank)]["reference_sha256"]:
            raise ValueError("Block 22 output reference failed staging authentication")
        staged[name] = raw
    for name, content in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        records.append(item)
elif sys.argv[3:4] == ["--apply-first-decode-gdn22-stock-solo"] and len(sys.argv) == 7:
    worker, certificate_file, payload_dir = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = ('            if self.prefix.endswith(".layers.22.linear_attn"):\n'
              '                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands\n'
              '\n                capture_gdn_operands(22,')
    edit("target/qwen_gdn_linear_attn.py", anchor, """            if self.prefix.endswith(".layers.22.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_output

                projected_states_qkvz = intervene_first_decode_output(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=22,
                )
""" + anchor)
    evidence = new / "observer/forced-mode"
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(certificate_file.read_text())
    if report["run"] != old.name or report["position"] != 49:
        raise ValueError("Block 22 stock solo certificate belongs to another replay")
    staged = {"gdn22-qkvz-causal-certificate.json": certificate_file.read_bytes(),
              "first-decode-gdn22-qkvz-solo-causal": b""}
    for rank in (0, 1):
        name = f"gdn22-qkvz-stock-solo-rank-{rank}.bf16"
        raw = (payload_dir / name).read_bytes()
        if len(raw) != 12288 or hashlib.sha256(raw).hexdigest() != report["ranks"][str(rank)]["stock_output_sha256"]["solo"]:
            raise ValueError("Block 22 stock solo payload failed staging authentication")
        staged[name] = raw
    for name, content in staged.items():
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        records.append(item)
elif len(sys.argv) == 7 and sys.argv[3] in ("--apply-first-decode-gdn21", "--apply-first-decode-gdn24"):
    layer = 21 if sys.argv[3].endswith("21") else 24
    worker, certificate_file, payload = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    anchor = (f'            if self.prefix.endswith(".layers.{layer}.linear_attn"):\n'
              '                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands\n'
              f'\n                capture_gdn_operands({layer},')
    edit("target/qwen_gdn_linear_attn.py", anchor, f"""            if self.prefix.endswith(".layers.{layer}.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_output

                projected_states_qkvz = intervene_first_decode_output(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer={layer},
                )
""" + anchor)
    evidence = new / "observer/forced-mode"
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(certificate_file.read_text())
    reference = payload.read_bytes()
    if (report["run"] != old.name or report["position"] != 49 or len(reference) != 12288
            or hashlib.sha256(reference).hexdigest() != report["ranks"]["0"]["reference_sha256"]):
        raise ValueError(f"Block {layer} reference failed staging authentication")
    for name, content in (
        (f"gdn{layer}-qkvz-causal-certificate.json", certificate_file.read_bytes()),
        (f"gdn{layer}-qkvz-rank-0.bf16", reference),
        (f"first-decode-gdn{layer}-qkvz-causal", b""),
    ):
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        records.append(item)
elif len(sys.argv) == 5 and sys.argv[3] in (
    "--capture-first-decode-gdn20-21", "--capture-first-decode-gdn22", "--capture-first-decode-gdn24",
):
    layers, marker_name = {
        "--capture-first-decode-gdn20-21": ((20, 21), "first-decode-gdn20-21-operands"),
        "--capture-first-decode-gdn22": ((22,), "first-decode-gdn22-operands"),
        "--capture-first-decode-gdn24": ((24,), "first-decode-gdn24-operands"),
    }[sys.argv[3]]
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    for layer in layers:
        anchor = ('            if self.prefix.endswith(".layers.21.linear_attn"):\n'
                  '                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_gdn_operands\n'
                  '\n                capture_gdn_operands(21,')
        edit("target/qwen_gdn_linear_attn.py", anchor, f"""            if self.prefix.endswith(".layers.{layer}.linear_attn"):
                from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer as observe_qkvz

                observe_qkvz("gdn{layer}.qkvz_raw", projected_states_qkvz)
                capture_first_decode_qkv(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz,
                    output_width=6144, part="gdn{layer}-qkvz",
                )
""" + anchor)
        anchor = f'            observe_target_layer("gdn{layer}.out_local", output_parallel)\n'
        edit("target/linear.py", anchor, anchor + f"""            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            capture_first_decode_qkv(
                input_parallel, self.weight, output_parallel, output_width=2048, part="gdn{layer}-out",
            )
""")
    if layers == (24,):
        anchor = '            observe_target_layer("qsa23.out_local", output_parallel)\n'
        edit("target/linear.py", anchor, anchor + """            from qwen_r9700_lab.qwen4_forced_worker import capture_first_decode_qkv

            capture_first_decode_qkv(
                input_parallel, self.weight, output_parallel, output_width=2048, part="qsa23-out",
            )
""")
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode" / marker_name
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-first-decode-carry20-21"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    edit("gate/radiance_grouped_observer.py", '"layer22.", "gdn22.")):',
         '"layer20.", "gdn20.", "layer21.", "gdn21.", "layer22.", "gdn22.")):')
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-carry20-21-enabled"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--trace-first-decode-block22"] and len(sys.argv) == 5:
    shutil.copyfile(Path(sys.argv[4]), new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    edit("gate/radiance_grouped_observer.py", '"layer19.", "qsa19.")):',
         '"layer19.", "qsa19.", "layer22.", "gdn22.")):')
    model = "target/qwen4-model.py"
    edit(model, "            if layer_idx <= 19:\n", "            if layer_idx <= 22:\n")
    for boundary in (
        '        if self.layer_idx == 19:\n            observe_target_layer("layer19.after_ple", hidden_states)\n',
        '        if self.layer_idx == 19:\n            observe_target_layer("layer19.attention_residual", hidden_states)\n'
        '            if injection is not None:\n                observe_target_layer("layer19.attention_injection", injection)\n',
    ):
        edit(model, boundary, boundary.replace("19", "22") + boundary)
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    marker = new / "observer/forced-mode/first-decode-block22-enabled"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:4] == ["--apply-first-decode-block19"] and len(sys.argv) == 7:
    worker, certificate_file, payload = map(Path, sys.argv[4:7])
    shutil.copyfile(worker, new / "gate/forced-tools/qwen_r9700_lab/qwen4_forced_worker.py")
    hook = '            observe_target_layer("qsa19.out_local", output_parallel)\n'
    edit("target/linear.py", hook, hook + """            from qwen_r9700_lab.qwen4_forced_worker import intervene_first_decode_output

            output_parallel = intervene_first_decode_output(input_parallel, self.weight, output_parallel, layer=19)
""")
    evidence = new / "observer/forced-mode"
    (new / "observer/forced-history").mkdir(mode=0o700, exist_ok=True)
    report = json.loads(certificate_file.read_text())
    reference = payload.read_bytes()
    if (report["run"] != old.name or report["position"] != 49 or len(reference) != 4096
            or hashlib.sha256(reference).hexdigest() != report["ranks"]["1"]["reference_sha256"]):
        raise ValueError("Block 19 reference failed staging authentication")
    for name, content in (
        ("qsa19-out-causal-certificate.json", certificate_file.read_bytes()),
        ("qsa19-out-rank-1.bf16", reference),
        ("first-decode-qsa19-out-causal", b""),
    ):
        item = evidence / name
        fd = os.open(item, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        records.append(item)
elif sys.argv[3:] == ["--trace-next-wire-vocabulary"]:
    path = "gate/radiance_grouped_observer.py"
    scope = '    if marker.is_file() and _SUCCESSOR_PACKET is not None and ('
    edit(path, scope, """    if _NEXT_WIRE_PACKET is not None:
        packet = _NEXT_WIRE_PACKET
        enabled = True
    elif marker.is_file() and _SUCCESSOR_PACKET is not None and (""")
    anchor = '    marker = directory / "target-verifier-successor-final-trace"'
    edit(path, anchor, """    packet = _NEXT_WIRE_PACKET
    if packet is not None:
        import torch

        rank, step, slot = (packet[key] for key in ("rank", "step", "next_wire_slot"))
        rows = packet["real_rows"]
        start = packet["logit_offsets"][slot]
        if (rows, start, step) not in ((4, 0, 6), (8, 4, 9)):
            raise ValueError("position-56 vocabulary placement changed")
        if (hidden.shape != (rows, 2048) or logits.shape != (rows, 124160)
                or weight.shape != (124160, 2048)
                or any(t.dtype != torch.bfloat16 for t in (hidden, logits, weight))):
            raise ValueError("position-56 vocabulary descriptor changed")
        evidence = {
            "hidden": hidden[start:start + 1].detach().cpu().contiguous(),
            "local": logits[start:start + 1].detach().cpu().contiguous(),
        }
        digest = hashlib.sha256()
        for chunk in weight.detach().split(1024):
            digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
        evidence["weight_sha256"] = digest.hexdigest()
        with open(directory / f"next-wire-vocabulary-rank-{rank}.pt",
                  "xb", opener=_open_private_capture) as stream:
            torch.save(evidence, stream)
        return logits
""" + anchor)
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-vocabulary-causal":
    plan = json.loads(Path(sys.argv[4]).read_text())["ranks"]
    if set(plan) != {"0", "1"} or sys.argv[5] not in ("solo", "mixed"):
        raise ValueError("Expected two referenced vocabulary shards and an explicit arm")
    arm = sys.argv[5]
    guard = {rank: {**{key: cell[key] for key in ("weight_sha256", "input_sha256", "reference_sha256")},
                    "stock_sha256": cell[arm]["stock_sha256"]}
             for rank, cell in plan.items()}
    raw = json.dumps(guard, sort_keys=True).encode()
    for name, payload in (("next-wire-vocabulary.config", raw),
                          ("next-wire-vocabulary.seal", hashlib.sha256(raw).hexdigest().encode())):
        item = new / "observer/panel-3" / name
        item.write_bytes(payload)
        records.append(item)
    path = "gate/successor_vocabulary_staged.py"
    edit(path, "hidden.shape != (4, 2048)", "hidden.shape not in ((1, 2048), (4, 2048))")
    path = "gate/radiance_grouped_observer.py"
    anchor = "            torch.save(evidence, stream)\n        return logits"
    edit(path, anchor, """            torch.save(evidence, stream)
        raw = (directory / "next-wire-vocabulary.config").read_bytes()
        if len(raw) > 4096 or hashlib.sha256(raw).hexdigest() != (
            directory / "next-wire-vocabulary.seal"
        ).read_text():
            raise ValueError("position-56 vocabulary reference seal mismatch")
        cell = json.loads(raw)[str(rank)]
        from successor_gdn_staged_holdout import digest as tensor_digest
        from successor_vocabulary_staged import project_focal

        if (tensor_digest(evidence["hidden"]) != cell["input_sha256"]
                or tensor_digest(evidence["local"]) != cell["stock_sha256"]
                or evidence["weight_sha256"] != cell["weight_sha256"]):
            raise ValueError("position-56 vocabulary operands disagree with CPU reference")
        exact, metrics = project_focal(hidden[start:start + 1], weight)
        result = logits.clone()
        result[start:start + 1].copy_(exact)
        peers_exact = torch.equal(result[:start], logits[:start]) and torch.equal(result[start + 1:], logits[start + 1:])
        if not peers_exact or tensor_digest(result[start:start + 1]) != cell["reference_sha256"]:
            raise ValueError("position-56 vocabulary replay changed a peer or disagreed with CPU reference")
        with (directory / f"next-wire-vocabulary-causal-rank-{rank}.json").open("x") as stream:
            json.dump(dict(rank=rank, step=step, position=56, peers_exact=peers_exact,
                           reference_sha256=cell["reference_sha256"], metrics=metrics), stream)
        return result""")
elif sys.argv[3:] == ["--trace-next-wire-gdn38"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN37 = {}\n", "_NEXT_WIRE_GDN37 = {}\n_NEXT_WIRE_GDN38 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN37", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN37", "_NEXT_WIRE_GDN38", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn37(")
    end = observer.index("def observe_next_wire_block2(", start)
    hooks = observer[start:end]
    edit(path, hooks, hooks + hooks.replace("gdn37", "gdn38").replace("GDN37", "GDN38")
         .replace(".layers.37.linear_attn", ".layers.38.linear_attn"))
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN37\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("gdn37", "gdn38").replace("GDN37", "GDN38"))
    edit(path, "next-wire-block37-rank-", "next-wire-block38-rank-")

    path = "target/qwen4-model.py"
    for call in (
        'from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2\n\n            observe_next_wire_block2("post_ple", hidden_states)',
        'from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2\n\n            observe_next_wire_block2("mlp_result", mlp_out)',
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 37:\n            " + call
        edit(path, anchor, anchor.replace("== 37:", "== 38:"))
    edit(path, '                    observe_next_wire_block2(f"shared_{site}_input", inputs[0])\n'
         '                    observe_next_wire_block2(f"shared_{site}_output", result)\n', "")
    observer = "gate/radiance_grouped_observer.py"
    edit(observer, "len(_NEXT_WIRE_BLOCK2) >= 19", "len(_NEXT_WIRE_BLOCK2) >= 13")
    edit(observer, ', "shared",\n'
         '                    "shared_gate_up_input", "shared_gate_up_output",\n'
         '                    "shared_down_input", "shared_down_output",\n'
         '                    "shared_gate_input", "shared_gate_output"}', ', "shared"}')
    path = "target/moe_runner.py"
    for statement in (
        'observe_next_wire_block2("moe_input", hidden_states)',
        'observe_next_wire_block2("routed", fused_output)',
    ):
        anchor = ('        if self.layer_name.endswith(".layers.37.mlp.experts"):\n'
                  '            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2\n\n'
                  '            ' + statement)
        edit(path, anchor, anchor.replace(".layers.37.", ".layers.38."))
    path = "target/linear.py"
    anchor = '        if self.prefix.endswith(".layers.19.self_attn.o_proj"):'
    edit(path, anchor, """        if self.prefix.endswith(".layers.38.linear_attn.out_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn38

            observe_next_wire_gdn38(self, "local_output", inputs=input_parallel, values=output_parallel)
""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    for line in (new / path).read_text().splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn37(", "observe_next_wire_gdn37_state(")):
            extra = line.replace("gdn37", "gdn38")
            name = "observe_next_wire_gdn38_state" if "_state(" in extra else "observe_next_wire_gdn38"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, "\n" + line + "\n", "\n" + line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + name + "\n" + extra + "\n")
elif sys.argv[3:] == ["--trace-next-wire-gdn37"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN29 = {}\n", "_NEXT_WIRE_GDN29 = {}\n_NEXT_WIRE_GDN37 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN29", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN29", "_NEXT_WIRE_GDN37", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn29(")
    end = observer.index("def observe_next_wire_block2(", start)
    hooks = observer[start:end]
    edit(path, hooks, hooks + hooks.replace("gdn29", "gdn37").replace("GDN29", "GDN37")
         .replace(".layers.29.linear_attn", ".layers.37.linear_attn"))
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN29\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("gdn29", "gdn37").replace("GDN29", "GDN37"))
    edit(path, "next-wire-block29-rank-", "next-wire-block37-rank-")

    path = "target/qwen4-model.py"
    for call in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 29:\n            " + call
        edit(path, anchor, anchor.replace("== 29:", "== 37:"))
    path = "target/linear.py"
    anchor = '        if self.prefix.endswith(".layers.19.self_attn.o_proj"):'
    edit(path, anchor, """        if self.prefix.endswith(".layers.37.linear_attn.out_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn37

            observe_next_wire_gdn37(self, "local_output", inputs=input_parallel, values=output_parallel)
""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    for line in (new / path).read_text().splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn29(", "observe_next_wire_gdn29_state(")):
            extra = line.replace("gdn29", "gdn37")
            name = "observe_next_wire_gdn37_state" if "_state(" in extra else "observe_next_wire_gdn37"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, "\n" + line + "\n", "\n" + line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + name + "\n" + extra + "\n")
elif sys.argv[3:] == ["--trace-next-wire-gdn29"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN25 = {}\n", "_NEXT_WIRE_GDN25 = {}\n_NEXT_WIRE_GDN29 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN25", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN25", "_NEXT_WIRE_GDN29", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn25(")
    end = observer.index("def observe_next_wire_block2(", start)
    native_hooks = observer[start:end]
    # Reuse the proven native capture contract with independent state storage.
    extra_hooks = native_hooks.replace("gdn25", "gdn29").replace("GDN25", "GDN29")
    extra_hooks = extra_hooks.replace(".layers.25.linear_attn", ".layers.29.linear_attn")
    edit(path, native_hooks, native_hooks + extra_hooks)
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN25\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("GDN25", "GDN29").replace("gdn25", "gdn29"))

    # The Block 18 observer also captures the output path and local GEMM.
    path = "gate/radiance_grouped_observer.py"
    edit(path, "next-wire-block25-rank-", "next-wire-block29-rank-")
    path = "target/qwen4-model.py"
    for first in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 25:\n            " + first
        edit(path, anchor, anchor.replace("== 25:", "== 29:"))
    path = "target/linear.py"
    anchor = '        if self.prefix.endswith(".layers.19.self_attn.o_proj"):'
    edit(path, anchor, """        if self.prefix.endswith(".layers.29.linear_attn.out_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn29

            observe_next_wire_gdn29(self, "local_output", inputs=input_parallel, values=output_parallel)
""" + anchor)
    import ast

    linear = ast.parse((new / path).read_text())
    for layer, callback in ((25, "replay_next_wire_gdn25_output"), (29, "observe_next_wire_gdn29")):
        branches = [node for node in ast.walk(linear) if isinstance(node, ast.If)
                    and f".layers.{layer}.linear_attn.out_proj" in ast.unparse(node.test)]
        calls = [node for branch in branches for node in ast.walk(branch)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == callback]
        if len(calls) != 1:
            raise ValueError(f"Block {layer} projection callback escaped its layer guard")
    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    for line in source.splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn25(", "observe_next_wire_gdn25_state(")):
            extra = line.replace("gdn25", "gdn29")
            names = "observe_next_wire_gdn29_state" if "_state(" in extra else "observe_next_wire_gdn29"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, "\n" + line + "\n", "\n" + line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + names + "\n" + extra + "\n")
elif sys.argv[3:] == ["--trace-next-wire-gdn25"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN22 = {}\n", "_NEXT_WIRE_GDN22 = {}\n_NEXT_WIRE_GDN25 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN22", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN22", "_NEXT_WIRE_GDN25", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn22(")
    end = observer.index("def observe_next_wire_block2(", start)
    native_hooks = observer[start:end]
    # Reuse the proven native capture contract with independent state storage.
    extra_hooks = native_hooks.replace("gdn22", "gdn25").replace("GDN22", "GDN25")
    extra_hooks = extra_hooks.replace(".layers.22.linear_attn", ".layers.25.linear_attn")
    edit(path, native_hooks, native_hooks + extra_hooks)
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN22\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("GDN22", "GDN25").replace("gdn22", "gdn25"))

    # The Block 18 observer also captures the output path and local GEMM.
    path = "gate/radiance_grouped_observer.py"
    edit(path, "next-wire-block22-rank-", "next-wire-block25-rank-")
    path = "target/qwen4-model.py"
    for first in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 22:\n            " + first
        edit(path, anchor, anchor.replace("== 22:", "== 25:"))
    path = "target/linear.py"
    anchor = '        if self.prefix.endswith(".layers.19.self_attn.o_proj"):'
    edit(path, anchor, """        if self.prefix.endswith(".layers.25.linear_attn.out_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn25

            observe_next_wire_gdn25(self, "local_output", inputs=input_parallel, values=output_parallel)
""" + anchor)
    import ast

    linear = ast.parse((new / path).read_text())
    for layer, callback in ((20, "replay_next_wire_gdn20_output"), (25, "observe_next_wire_gdn25")):
        branches = [node for node in ast.walk(linear) if isinstance(node, ast.If)
                    and f".layers.{layer}.linear_attn.out_proj" in ast.unparse(node.test)]
        calls = [node for branch in branches for node in ast.walk(branch)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == callback]
        if len(calls) != 1:
            raise ValueError(f"Block {layer} projection callback escaped its layer guard")
    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    for line in source.splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn22(", "observe_next_wire_gdn22_state(")):
            extra = line.replace("gdn22", "gdn25")
            names = "observe_next_wire_gdn25_state" if "_state(" in extra else "observe_next_wire_gdn25"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, "\n" + line + "\n", "\n" + line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + names + "\n" + extra + "\n")
elif sys.argv[3:] == ["--trace-next-wire-gdn22"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN20 = {}\n", "_NEXT_WIRE_GDN20 = {}\n_NEXT_WIRE_GDN22 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN20", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN20", "_NEXT_WIRE_GDN22", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn20(")
    end = observer.index("def observe_next_wire_block2(", start)
    native_hooks = observer[start:end]
    # Reuse the proven native capture contract with independent state storage.
    extra_hooks = native_hooks.replace("gdn20", "gdn22").replace("GDN20", "GDN22")
    extra_hooks = extra_hooks.replace(".layers.20.linear_attn", ".layers.22.linear_attn")
    edit(path, native_hooks, native_hooks + extra_hooks)
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN20\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("GDN20", "GDN22").replace("gdn20", "gdn22"))

    # The Block 18 observer also captures the output path and local GEMM.
    path = "gate/radiance_grouped_observer.py"
    edit(path, "next-wire-block20-rank-", "next-wire-block22-rank-")
    path = "target/qwen4-model.py"
    for first in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 20:\n            " + first
        edit(path, anchor, anchor.replace("== 20:", "== 22:"))
    path = "target/linear.py"
    anchor = '        if self.prefix.endswith(".layers.19.self_attn.o_proj"):'
    edit(path, anchor, """        if self.prefix.endswith(".layers.22.linear_attn.out_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn22

            observe_next_wire_gdn22(self, "local_output", inputs=input_parallel, values=output_parallel)
""" + anchor)
    import ast

    linear = ast.parse((new / path).read_text())
    for layer, callback in ((20, "replay_next_wire_gdn20_output"), (22, "observe_next_wire_gdn22")):
        branches = [node for node in ast.walk(linear) if isinstance(node, ast.If)
                    and f".layers.{layer}.linear_attn.out_proj" in ast.unparse(node.test)]
        calls = [node for branch in branches for node in ast.walk(branch)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == callback]
        if len(calls) != 1:
            raise ValueError(f"Block {layer} projection callback escaped its layer guard")
    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    for line in source.splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn20(", "observe_next_wire_gdn20_state(")):
            extra = line.replace("gdn20", "gdn22")
            names = "observe_next_wire_gdn22_state" if "_state(" in extra else "observe_next_wire_gdn22"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, "\n" + line + "\n", "\n" + line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + names + "\n" + extra + "\n")
elif sys.argv[3:] == ["--trace-next-wire-gdn20"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN18 = {}\n", "_NEXT_WIRE_GDN18 = {}\n_NEXT_WIRE_GDN20 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN18", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN18", "_NEXT_WIRE_GDN20", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn18(")
    end = observer.index("def observe_next_wire_block2(", start)
    native_hooks = observer[start:end]
    # Reuse the proven native capture contract with independent state storage.
    extra_hooks = native_hooks.replace("gdn18", "gdn20").replace("GDN18", "GDN20")
    extra_hooks = extra_hooks.replace(".layers.18.linear_attn", ".layers.20.linear_attn")
    edit(path, native_hooks, native_hooks + extra_hooks)
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN18\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("GDN18", "GDN20").replace("gdn18", "gdn20"))

    # The Block 18 observer also captures the output path and local GEMM.
    path = "gate/radiance_grouped_observer.py"
    edit(path, "next-wire-block19-rank-", "next-wire-block20-rank-")
    path = "target/qwen4-model.py"
    for first in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 19:\n            " + first
        edit(path, anchor, anchor.replace("== 19:", "== 20:"))
    path = "target/linear.py"
    anchor = '        if self.prefix.endswith(".layers.19.self_attn.o_proj"):'
    edit(path, anchor, """        if self.prefix.endswith(".layers.20.linear_attn.out_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_gdn20

            observe_next_wire_gdn20(self, "local_output", inputs=input_parallel, values=output_parallel)
""" + anchor)
    import ast

    linear = ast.parse((new / path).read_text())
    for layer, callback in ((18, "replay_next_wire_gdn18_output"), (20, "observe_next_wire_gdn20")):
        branches = [node for node in ast.walk(linear) if isinstance(node, ast.If)
                    and f".layers.{layer}.linear_attn.out_proj" in ast.unparse(node.test)]
        calls = [node for branch in branches for node in ast.walk(branch)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == callback]
        if len(calls) != 1:
            raise ValueError(f"Block {layer} projection callback escaped its layer guard")
    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    for line in source.splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn18(", "observe_next_wire_gdn18_state(")):
            extra = line.replace("gdn18", "gdn20")
            names = "observe_next_wire_gdn20_state" if "_state(" in extra else "observe_next_wire_gdn20"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, "\n" + line + "\n", "\n" + line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + names + "\n" + extra + "\n")
elif sys.argv[3:] == ["--trace-next-wire-gdn18"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN14 = {}\n", "_NEXT_WIRE_GDN14 = {}\n_NEXT_WIRE_GDN18 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN14", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN14", "_NEXT_WIRE_GDN18", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn14(")
    end = observer.index("def observe_next_wire_block2(", start)
    native_hooks = observer[start:end]
    # Reuse the proven native capture contract with independent state storage.
    extra_hooks = native_hooks.replace("gdn14", "gdn18").replace("GDN14", "GDN18")
    extra_hooks = extra_hooks.replace(".layers.14.linear_attn", ".layers.18.linear_attn")
    edit(path, native_hooks, native_hooks + extra_hooks)
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN14\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("GDN14", "GDN18").replace("gdn14", "gdn18"))

    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    for line in source.splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn14(", "observe_next_wire_gdn14_state(")):
            extra = line.replace("gdn14", "gdn18")
            names = "observe_next_wire_gdn18_state" if "_state(" in extra else "observe_next_wire_gdn18"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, line + "\n", line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + names + "\n" + extra + "\n")
elif sys.argv[3:] == ["--trace-next-wire-gdn14"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_GDN2 = {}\n", "_NEXT_WIRE_GDN2 = {}\n_NEXT_WIRE_GDN14 = {}\n")
    edit(path, '"_NEXT_WIRE_GDN2", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_GDN2", "_NEXT_WIRE_GDN14", "_SUCCESSOR_QKVZ_FRAME"')
    observer = (new / path).read_text()
    start = observer.index("def observe_next_wire_gdn2(")
    end = observer.index("def observe_next_wire_block2(", start)
    native_hooks = observer[start:end]
    # Reuse the proven native capture contract with independent state storage.
    extra_hooks = native_hooks.replace("gdn2", "gdn14").replace("GDN2", "GDN14")
    extra_hooks = extra_hooks.replace(".layers.2.linear_attn", ".layers.14.linear_attn")
    edit(path, native_hooks, native_hooks + extra_hooks)
    observer = (new / path).read_text()
    start = observer.index("        trace = _NEXT_WIRE_GDN2\n")
    end = observer.index("conv_index=conv_index, recurrent_index=recurrent_index, stages=data), stream)", start)
    end = observer.index("\n", end) + 1
    drain = observer[start:end]
    edit(path, drain, drain + drain.replace("GDN2", "GDN14").replace("gdn2", "gdn14"))

    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    for line in source.splitlines():
        if line.lstrip().startswith(("observe_next_wire_gdn2(", "observe_next_wire_gdn2_state(")):
            extra = line.replace("gdn2", "gdn14")
            names = "observe_next_wire_gdn14_state" if "_state(" in extra else "observe_next_wire_gdn14"
            indent = line[:len(line) - len(line.lstrip())]
            edit(path, line + "\n", line + "\n" + indent +
                 "from vllm.v1.worker.gpu.radiance_grouped_observer import " + names + "\n" + extra + "\n")
elif len(sys.argv) == 6 and sys.argv[3] in {
    "--next-wire-gdn25-out-causal", "--next-wire-gdn29-out-causal",
}:
    block, ranks = (25, (1,)) if sys.argv[3].startswith("--next-wire-gdn25") else (29, (0, 1))
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    for rank in ranks:
        state = json.loads((observer / f"next-wire-gdn{block}-rank-{rank}.json").read_text())
        step = state["step"]
        packet = json.loads((observer / f"packet-rank-{rank}-step-{step:03}.json").read_text())
        slot = packet["next_wire_slot"]
        first = packet["query_starts"][slot]
        if packet["positions"][first] != 56 or state["rank"] != rank:
            raise ValueError(f"Block {block} output replay requires the paired position-56 witness")
        guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                     input_sha256=state["stages"]["local_output"]["inputs"],
                     stock_sha256=state["stages"]["local_output"]["values"],
                     weight_sha256=weights[str(rank)])
        raw = json.dumps(guard, sort_keys=True).encode()
        stem = f"next-wire-gdn{block}-causal-out-rank-{rank}"
        for name, payload in ((f"{stem}.config", raw),
                              (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
            item = new / "observer/panel-3" / name
            item.write_bytes(payload)
            records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def replay_next_wire_gdn18_output(")
    end = source.index("\ndef ", start + 1) + 1
    replay = source[start:end]
    next_replay = replay.replace("gdn18", f"gdn{block}").replace("block=18", f"block={block}")
    if block == 29:
        next_replay = next_replay.replace(' or packet["rank"] != 1', "")
        next_replay = next_replay.replace(
            '"next-wire-gdn29-causal-out-rank-1.seal"',
            """f"next-wire-gdn29-causal-out-rank-{packet['rank']}.seal" """.rstrip(),
        )
    edit(path, replay, replay + next_replay)
    path = "target/linear.py"
    anchor = f'            observe_next_wire_gdn{block}(self, "local_output", inputs=input_parallel, values=output_parallel)'
    edit(path, anchor, anchor + f"""
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_next_wire_gdn{block}_output

            output_parallel = replay_next_wire_gdn{block}_output(input_parallel, self.weight, output_parallel)""")
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-gdn20-out-causal":
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    state = json.loads((observer / "next-wire-gdn20-rank-0.json").read_text())
    step = state["step"]
    packet = json.loads((observer / f"packet-rank-0-step-{step:03}.json").read_text())
    slot = packet["next_wire_slot"]
    first = packet["query_starts"][slot]
    if packet["positions"][first] != 56 or state["rank"] != 0:
        raise ValueError("Block 20 output replay requires the paired position-56 witness")
    guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                 input_sha256=state["stages"]["local_output"]["inputs"],
                 stock_sha256=state["stages"]["local_output"]["values"], weight_sha256=weights["0"])
    raw = json.dumps(guard, sort_keys=True).encode()
    stem = "next-wire-gdn20-causal-out-rank-0"
    for name, payload in ((f"{stem}.config", raw),
                          (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
        item = new / "observer/panel-3" / name
        item.write_bytes(payload)
        records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def replay_next_wire_gdn18_output(")
    end = source.index("def observe_next_wire_gdn18(", start)
    replay = source[start:end]
    next_replay = replay.replace("gdn18", "gdn20").replace("block=18", "block=20")
    next_replay = next_replay.replace('packet["rank"] != 1', 'packet["rank"] != 0')
    next_replay = next_replay.replace("gdn20-causal-out-rank-1", "gdn20-causal-out-rank-0")
    edit(path, replay, replay + next_replay)
    path = "target/linear.py"
    anchor = '            observe_next_wire_gdn20(self, "local_output", inputs=input_parallel, values=output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_next_wire_gdn20_output

            output_parallel = replay_next_wire_gdn20_output(input_parallel, self.weight, output_parallel)""")
elif len(sys.argv) == 6 and sys.argv[3] == "--next-wire-qsa19-out-causal":
    weights = json.loads(Path(sys.argv[4]).read_text())
    observer = old / "observer/panel-3"
    state = json.loads((observer / "next-wire-qsa19-rank-0.json").read_text())
    step = state["step"]
    packet = json.loads((observer / f"packet-rank-0-step-{step:03}.json").read_text())
    slot = packet["next_wire_slot"]
    first = packet["query_starts"][slot]
    if packet["positions"][first] != 56 or state["rank"] != 0:
        raise ValueError("Block 19 output replay requires the paired position-56 witness")
    guard = dict(step=step, slot=slot, first=first, rows=packet["real_rows"],
                 input_sha256=state["stages"]["local-input"],
                 stock_sha256=state["stages"]["local-output"], weight_sha256=weights["0"])
    raw = json.dumps(guard, sort_keys=True).encode()
    stem = "next-wire-gdn19-causal-out-rank-0"
    for name, payload in ((f"{stem}.config", raw),
                          (f"{stem}.seal", hashlib.sha256(raw).hexdigest().encode())):
        item = new / "observer/panel-3" / name
        item.write_bytes(payload)
        records.append(item)
    module = new / "gate/successor_gdn_staged_holdout.py"
    shutil.copyfile(sys.argv[5], module)
    compile(module.read_text(), str(module), "exec")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def replay_next_wire_gdn18_output(")
    end = source.index("def observe_next_wire_gdn18(", start)
    replay = source[start:end]
    next_replay = replay.replace("gdn18", "qsa19").replace("block=18", "block=19")
    next_replay = next_replay.replace('packet["rank"] != 1', 'packet["rank"] != 0')
    next_replay = next_replay.replace("qsa19-causal-out-rank-1", "gdn19-causal-out-rank-0")
    edit(path, replay, replay + next_replay)
    path = "target/linear.py"
    anchor = '            observe_next_wire_qsa19("local-output", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_next_wire_qsa19_output

            output_parallel = replay_next_wire_qsa19_output(input_parallel, self.weight, output_parallel)""")
elif sys.argv[3:] == ["--trace-next-wire-qsa19-local"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'len(_NEXT_WIRE_QSA19) >= 12', 'len(_NEXT_WIRE_QSA19) >= 14')
    edit(path, '"attention-result", "projection-input", "projection-output"}',
         '"attention-result", "projection-input", "projection-output", "local-input", "local-output"}')
    path = "target/linear.py"
    anchor = "        if self.reduce_results and self.tp_size > 1:\n            output = tensor_model_parallel_all_reduce(output_parallel)"
    edit(path, anchor, """        if self.prefix.endswith(".layers.19.self_attn.o_proj"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_qsa19

            observe_next_wire_qsa19("local-input", input_parallel)
            observe_next_wire_qsa19("local-output", output_parallel)
""" + anchor)
elif sys.argv[3:] == ["--trace-next-wire-qsa19"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_BLOCK2 = {}\n", "_NEXT_WIRE_BLOCK2 = {}\n_NEXT_WIRE_QSA19 = {}\n")
    edit(path, '"_NEXT_WIRE_BLOCK2", "_NEXT_WIRE_GDN2"', '"_NEXT_WIRE_BLOCK2", "_NEXT_WIRE_QSA19", "_NEXT_WIRE_GDN2"')
    anchor = "def observe_next_wire_block2(site, value):"
    edit(path, anchor, """def observe_next_wire_qsa19(site, value):
    packet = _NEXT_WIRE_PACKET
    if packet is None:
        return
    if (site in _NEXT_WIRE_QSA19 or len(_NEXT_WIRE_QSA19) >= 12
            or value.shape[0] < packet["real_rows"] or value[0].numel() > 8192
            or value.element_size() > 8):
        raise ValueError("unexpected Block 19 QSA capture descriptor")
    first = packet["query_starts"][packet["next_wire_slot"]]
    _NEXT_WIRE_QSA19[site] = value[first].detach().clone()


""" + anchor)
    anchor = '        with (root / f"next-wire-block19-rank-{rank}.json").open("x") as stream:\n            json.dump(dict(rank=rank, step=packet["step"], boundaries=boundaries), stream)'
    edit(path, anchor, anchor + """
        common = {"input", "raw-qkv", "effective-qkv", "selected", "main-query",
                  "attention-result", "projection-input", "projection-output"}
        if set(_NEXT_WIRE_QSA19) not in (common, common | {"query", "key", "value", "gate"}):
            raise ValueError(f"incomplete Block 19 QSA stages: {sorted(_NEXT_WIRE_QSA19)}")
        stages = {site: hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                  for site, value in _NEXT_WIRE_QSA19.items()}
        with (root / f"next-wire-qsa19-rank-{rank}.json").open("x") as stream:
            json.dump(dict(rank=rank, step=packet["step"], stages=stages), stream)
""")
    path = "target/qsa.py"
    for anchor, calls in (
        ('            observe_target_layer("qsa19.main-query", query)',
         '            observe_next_wire_qsa19("selected", selected)\n'
         '            observe_next_wire_qsa19("main-query", query)'),
        ('                observe_target_layer("qsa19." + stage, value)',
         '                observe_next_wire_qsa19(stage, value)'),
    ):
        indent = anchor[:len(anchor) - len(anchor.lstrip())]
        edit(path, anchor, anchor + "\n" + indent +
             "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_qsa19\n" + calls)
elif sys.argv[3:] == ["--trace-next-wire-block19"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "next-wire-block18-rank-", "next-wire-block19-rank-")
    edit(path, "next-wire Block 18 trace lost", "next-wire Block 19 trace lost")
    edit(path, "next-wire Block 18 tap exceeded", "next-wire Block 19 tap exceeded")
    path = "target/qwen4-model.py"
    for first in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 18:\n            " + first
        edit(path, anchor, anchor.replace("== 18:", "== 19:"))
elif sys.argv[3:] == ["--trace-next-wire-block18"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "next-wire-block14-rank-", "next-wire-block18-rank-")
    edit(path, "next-wire Block 14 trace lost", "next-wire Block 18 trace lost")
    edit(path, "next-wire Block 14 tap exceeded", "next-wire Block 18 tap exceeded")
    path = "target/qwen4-model.py"
    for first in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 14:\n            " + first
        edit(path, anchor, anchor.replace("== 14:", "== 18:"))
elif sys.argv[3:] == ["--trace-next-wire-block14"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "next-wire-block2-rank-", "next-wire-block14-rank-")
    edit(path, "next-wire Block 2 trace lost", "next-wire Block 14 trace lost")
    edit(path, "next-wire Block 2 tap exceeded", "next-wire Block 14 tap exceeded")
    # Move only the passive taps. Keep the native Block 2 intervention and
    # its independent stage receipts armed on the same position-56 packet.
    path = "target/qwen4-model.py"
    for first in (
        "from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2",
        "observe_next_wire_block2('attention_residual', hidden_states)",
        "observe_next_wire_block2('attention_result', attn_out)",
        "observe_next_wire_block2('mlp_residual', hidden_states)",
    ):
        anchor = "        if self.layer_idx == 2:\n            " + first
        edit(path, anchor, anchor.replace("== 2:", "== 14:"))
elif sys.argv[3:] == ["--trace-next-wire-block2"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_NEXT_WIRE_EXITS = {}\n", "_NEXT_WIRE_EXITS = {}\n_NEXT_WIRE_BLOCK2 = {}\n")
    edit(path, '"_NEXT_WIRE_EXITS", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_EXITS", "_NEXT_WIRE_BLOCK2", "_SUCCESSOR_QKVZ_FRAME"')
    anchor = "def observe_next_wire_decoder(layer, residual, block, injection):"
    edit(path, anchor, '''def observe_next_wire_block2(site, value):
    packet = _NEXT_WIRE_PACKET
    if packet is None:
        return
    if (site in _NEXT_WIRE_BLOCK2 or len(_NEXT_WIRE_BLOCK2) >= 8 or value is None
            or value.shape[0] != packet["real_rows"] or value[0].numel() > 8192
            or value.element_size() > 4):
        raise ValueError("next-wire Block 2 tap exceeded its focal descriptor")
    start = packet["query_starts"][packet["next_wire_slot"]]
    _NEXT_WIRE_BLOCK2[site] = value[start].detach().clone()


''' + anchor)
    anchor = '            json.dump(dict(rank=rank, step=packet["step"], layers=evidence), stream)'
    edit(path, anchor, anchor + '''
        expected = {"post_ple", "attention_residual", "attention_input", "attention_injection",
                    "attention_result", "mlp_residual", "mlp_input", "mlp_injection"}
        if set(_NEXT_WIRE_BLOCK2) != expected:
            raise ValueError("next-wire Block 2 trace lost an operation boundary")
        boundaries = {site: hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                      for site, value in _NEXT_WIRE_BLOCK2.items()}
        with (root / f"next-wire-block2-rank-{rank}.json").open("x") as stream:
            json.dump(dict(rank=rank, step=packet["step"], boundaries=boundaries), stream)
''')
    path = "target/qwen4-model.py"
    anchor = '        if observe_first_layer:\n            observe_target_layer("after_ple", hidden_states)'
    edit(path, anchor, '''        if self.layer_idx == 2:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_block2

            observe_next_wire_block2("post_ple", hidden_states)
''' + anchor)
    for anchor, calls in (
        ('        if observe_first_layer:\n            observe_target_layer("attention_input", block_input)',
         (("attention_residual", "hidden_states"), ("attention_input", "block_input"),
          ("attention_injection", "injection"))),
        ('        if observe_first_layer:\n            observe_target_layer("attention_result", attn_out)',
         (("attention_result", "attn_out"),)),
        ('        if observe_first_layer:\n            observe_target_layer("mlp_input", block_input)',
         (("mlp_residual", "hidden_states"), ("mlp_input", "block_input"), ("mlp_injection", "injection"))),
    ):
        edit(path, anchor, "        if self.layer_idx == 2:\n" +
             "".join(f"            observe_next_wire_block2({site!r}, {value})\n" for site, value in calls) + anchor)
elif sys.argv[3:] == ["--trace-next-wire-decoder"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "\n_NEXT_WIRE_PACKET = None\n", "\n_NEXT_WIRE_PACKET = None\n_NEXT_WIRE_EXITS = {}\n")
    edit(path, '"_NEXT_WIRE_PACKET", "_SUCCESSOR_QKVZ_FRAME"',
         '"_NEXT_WIRE_PACKET", "_NEXT_WIRE_EXITS", "_SUCCESSOR_QKVZ_FRAME"')
    anchor = "def drain_target_verifier(root, key):"
    edit(path, anchor, '''def observe_next_wire_decoder(layer, residual, block, injection):
    packet = _NEXT_WIRE_PACKET
    if packet is None:
        return
    rows = packet["real_rows"]
    start = packet["query_starts"][packet["next_wire_slot"]]
    if (len(_NEXT_WIRE_EXITS) >= 40 or layer in _NEXT_WIRE_EXITS
            or any(value is None or value.shape[0] != rows or value[0].numel() > 8192
                   or value.element_size() != 2 for value in (residual, block, injection))):
        raise ValueError("next-wire decoder tap exceeded its focal descriptor")
    # 40 layers, up to three single rows of 8192 two-byte elements per layer.
    _NEXT_WIRE_EXITS[layer] = tuple(value[start].detach().clone()
                                    for value in (residual, block, injection))


''' + anchor)
    anchor = 'def drain_target_verifier(root, key):\n    if not _TARGET_VERIFIER_FRAMES:'
    edit(path, anchor, '''def drain_target_verifier(root, key):
    if (root / "target-next-wire-emission").is_file():
        if set(_NEXT_WIRE_EXITS) != set(range(40)):
            raise ValueError("next-wire decoder trace lost a block")
        import torch

        packet = _PACKET_RECORDS[-1]
        rank = packet["rank"]
        evidence = {str(layer): {
            name: hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            for name, value in zip(("residual", "block", "injection"), tensors, strict=True)
        } for layer, tensors in _NEXT_WIRE_EXITS.items()}
        with (root / f"next-wire-decoder-rank-{rank}.json").open("x") as stream:
            json.dump(dict(rank=rank, step=packet["step"], layers=evidence), stream)
    if not _TARGET_VERIFIER_FRAMES:''')
    path = "target/qwen4-model.py"
    anchor = "            from vllm.v1.worker.gpu.radiance_grouped_observer import captures_decoder_exit"
    edit(path, anchor, '''            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_next_wire_decoder

            observe_next_wire_decoder(layer_idx, hidden_states, block_output, injection)
''' + anchor)
elif sys.argv[3:] == ["--trace-next-wire-emission"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "\n_SUCCESSOR_PACKET = None\n", "\n_SUCCESSOR_PACKET = None\n_NEXT_WIRE_PACKET = None\n")
    edit(path, "    global _PACKET_ARENA, _ACTIVE_PACKET, _SUCCESSOR_PACKET\n"
         "    _ACTIVE_PACKET = _SUCCESSOR_PACKET = None",
         "    global _PACKET_ARENA, _ACTIVE_PACKET, _SUCCESSOR_PACKET, _NEXT_WIRE_PACKET\n"
         "    _ACTIVE_PACKET = _SUCCESSOR_PACKET = _NEXT_WIRE_PACKET = None")
    edit(path, '"_ACTIVE_PACKET", "_SUCCESSOR_PACKET", "_SUCCESSOR_QKVZ_FRAME"',
         '"_ACTIVE_PACKET", "_SUCCESSOR_PACKET", "_NEXT_WIRE_PACKET", "_SUCCESSOR_QKVZ_FRAME"')
    edit(path, "    if not awaiting_successor and _PACKET_COUNTS.get(owners, 0) >= 3:",
         '''    awaiting_next_wire = (successor and (root / "target-next-wire-emission").is_file()
                          and step == limit["step"] + 2)
    if not (awaiting_successor or awaiting_next_wire) and _PACKET_COUNTS.get(owners, 0) >= 3:''')
    edit(path, '        packet["successor_slot"] = slot\n    elif not _retain_packet_in_diagnostic_prefix(root, packet):',
         '''        packet["successor_slot"] = slot
    elif awaiting_next_wire:
        previous = _PACKET_RECORDS[-1]
        owner = previous["owners"][previous["successor_slot"]]
        if owner not in packet["owners"]:
            return
        packet["next_wire_slot"] = packet["owners"].index(owner)
    elif not _retain_packet_in_diagnostic_prefix(root, packet):''')
    edit(path, "    if awaiting_successor:\n        _SUCCESSOR_PACKET = packet\n    else:",
         "    if awaiting_successor:\n        _SUCCESSOR_PACKET = packet\n"
         "    elif awaiting_next_wire:\n        _NEXT_WIRE_PACKET = packet\n    else:")
    edit(path, "    packet = _ACTIVE_PACKET or _SUCCESSOR_PACKET\n    directory = _observer_directory()",
         "    packet = _ACTIVE_PACKET or _SUCCESSOR_PACKET or _NEXT_WIRE_PACKET\n    directory = _observer_directory()")
    edit(path, '    if "successor_slot" in packet:\n        focus = [packet["successor_slot"]]',
         '    if "next_wire_slot" in packet:\n        focus = [packet["next_wire_slot"]]\n'
         '    elif "successor_slot" in packet:\n        focus = [packet["successor_slot"]]')
    edit(path, '    width = 1 + packet["proposed_drafts"][slot] if "successor_slot" in packet else 4',
         '    width = 1 + packet["proposed_drafts"][slot] if ("successor_slot" in packet or "next_wire_slot" in packet) else 4')
    edit(path, '    if draft_logits is not None:\n        if draft_logits.row_mapping is not None:',
         '    if draft_logits is not None and "next_wire_slot" not in packet:\n        if draft_logits.row_mapping is not None:')
    edit(path, '    if limit is not None and len(_PACKET_RECORDS) != limit["step"] + 1 + int(successor):',
         '''    next_wire = successor and (root / "target-next-wire-emission").is_file()
    if limit is not None and len(_PACKET_RECORDS) != limit["step"] + 1 + int(successor) + int(next_wire):''')
    edit(path, '        previous, following = _PACKET_RECORDS[-2:]',
         '        end = len(_PACKET_RECORDS) - int(next_wire)\n        previous, following = _PACKET_RECORDS[end - 2:end]')
    anchor = '            raise ValueError("verifier successor did not continue the sealed emission")'
    edit(path, anchor, anchor + '''
    if next_wire:
        continuation = _PACKET_RECORDS[-1]
        slot = continuation["next_wire_slot"]
        owner = continuation["owners"][slot]
        sample = next_values["sampled_count"].cpu().item()
        first = continuation["query_starts"][slot]
        actual_position = continuation["positions"][first]
        if (owner != next_record["owner"] or sample != 3
                or actual_position != 56
                or continuation["seed_hmac"][slot] != _token_hmac(key, [next_values["sampled_ids"][sample - 1].cpu().item()])):
            raise ValueError("next wire packet did not continue the accepted position-55 token")
''')
    anchor = '        logits = values["target_logits"].cpu().float()'
    edit(path, anchor, '''        packet = _PACKET_RECORDS[record["step"]]
        if "next_wire_slot" in packet:
            if packet["next_wire_slot"] != record["slot"]:
                raise ValueError("next wire score rows changed focal owner")
            record["first_query_hashes"] = {
                name: hashlib.sha256(values[name][0].cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                for name in ("hidden", "target_logits")
            }
''' + anchor)
    marker = new / "observer/panel-3/target-next-wire-emission"
    marker.touch(exist_ok=False)
    records.append(marker)
elif sys.argv[3:] == ["--coalescing-prefill-qsa3-out-capture"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'phase == "frontier.layer5.out_projection" and end - begin == 32',
         'phase == "frontier.qsa3.out-local" and end - begin == 32')
    edit(path, 'f"gdn5-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"qsa3-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    path = "target/linear.py"
    edit(path, "                retain_prefill_projection_weight(self.weight)\n", "")
    anchor = '            observe_target_layer("qsa.out_local", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_early_prefill_residual,
                retain_prefill_projection_weight,
            )

            retain_prefill_projection_weight(self.weight)
            observe_early_prefill_residual("frontier.qsa3.out-local",
                                           normalized=input_parallel, local=output_parallel)
""")
    path = "target/qsa.py"
    edit(path, 'if stage in ("raw-qkv", "effective-qkv", "projection-input", "projection-output"):',
         'if stage in ("projection-input", "projection-output"):')
elif sys.argv[3:] == ["--coalescing-prefill-qsa3-operations"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith("frontier.early.")',
         'and not phase.startswith("frontier.qsa3.")')
    path = "target/qsa.py"
    anchor = '                observe_target_layer("qsa." + stage, value)'
    edit(path, anchor, anchor + """
                if stage in ("raw-qkv", "effective-qkv", "projection-input", "projection-output"):
                    from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

                    observe_early_prefill_residual(f"frontier.qsa3.{stage}", value=value)
""")
elif sys.argv[3:] == ["--coalescing-prefill-qsa3-residual"]:
    path = "target/qwen4-model.py"
    edit(path, "        if 0 <= self.layer_idx <= 3:",
         "        if self.layer_idx in (2, 3):")
    for site, phase, extra in (
        ('        # Fuse a pending combine with this HC module\'s mix when possible.',
         "attention_hc_in", ", block=prev_block_output, injection=prev_injection"),
        ('        if self.layer_idx == 19:\n            observe_target_layer("layer19.attention_residual", hidden_states)',
         "attention_hc_out", ", block=block_input, injection=injection"),
        ('        hidden_states, block_input, injection = mlp_hc.combine_and_mix(',
         "mlp_hc_in", ", block=attn_out, injection=injection"),
    ):
        edit(path, site, f"""        if self.layer_idx == 3:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

            observe_early_prefill_residual("frontier.early.layer3.{phase}", residual=hidden_states{extra})
""" + site)
elif sys.argv[3:] == ["--coalescing-prefill-early-residual"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith(("frontier.layer4.", "frontier.layer5."))',
         'and not phase.startswith("frontier.early.")')
    anchor = "def observe_prefill_decoder_boundary(layer, phase, **operands):"
    edit(path, anchor, """def observe_early_prefill_residual(phase, **operands):
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    # The Block 4 GDN metadata authenticates the same scheduled token axes
    # at every early decoder boundary, including the QSA block.
    layers = [module for name, module in context.no_compile_layers.items()
              if name.endswith(".layers.4.linear_attn")]
    if len(layers) == 1:
        observe_prefill_decoder_boundary(layers[0], phase, **operands)


""" + anchor)
    path = "target/qwen4-model.py"
    anchor = "        return hidden_states, mlp_out, injection"
    edit(path, anchor, """        if 0 <= self.layer_idx <= 3:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_early_prefill_residual

            observe_early_prefill_residual(f"frontier.early.layer{self.layer_idx}.return", residual=hidden_states)
""" + anchor)
elif sys.argv[3:] == ["--coalescing-prefill-gdn4-residual"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and not phase.startswith("frontier.layer5.")',
         'and not phase.startswith(("frontier.layer4.", "frontier.layer5."))')
    path = "target/qwen4-model.py"
    phases = (
        ('        # Fuse a pending combine with this HC module\'s mix when possible.',
         "attention_hc_in", "residual=hidden_states, block=prev_block_output, injection=prev_injection"),
        ('        if self.layer_idx == 19:\n            observe_target_layer("layer19.attention_residual", hidden_states)',
         "attention_hc_out", "residual=hidden_states, block=block_input, injection=injection"),
        ('        hidden_states, block_input, injection = mlp_hc.combine_and_mix(',
         "mlp_hc_in", "residual=hidden_states, block=attn_out, injection=injection"),
        ('        return hidden_states, mlp_out, injection',
         "return", "residual=hidden_states, block=mlp_out, injection=injection"),
    )
    for site, name, operands in phases:
        edit(path, site, f"""        if self.layer_idx == 4:
            observe_prefill_decoder_boundary(self.linear_attn, "frontier.layer4.{name}", {operands})
""" + site)
elif sys.argv[3:] == ["--coalescing-prefill-gdn5-input"]:
    path = "target/qwen4-model.py"
    anchor = '            observe_target_layer("layer5.input", hidden_states)'
    edit(path, anchor, anchor + """
            observe_prefill_decoder_boundary(self.linear_attn, "frontier.layer5.entry",
                                             residual=hidden_states, carried=prev_block_output,
                                             injection=prev_injection)""")
    anchor = "        # Fuse a pending combine with this HC module's mix when possible."
    edit(path, anchor, """        if self.layer_idx == 5:
            observe_prefill_decoder_boundary(self.linear_attn, "frontier.layer5.hc_operands",
                                             residual=hidden_states, carried=prev_block_output,
                                             injection=prev_injection)
""" + anchor)
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'phase=phase, **{name: value[:tokens] for name, value in operands.items()},',
         'phase=phase, **{name: value[:tokens] for name, value in operands.items() if value is not None},')
elif sys.argv[3:] == ["--coalescing-prefill-gdn5-output"]:
    observer = "gate/radiance_grouped_observer.py"
    edit(observer, 'and not phase.startswith("frontier.layer4.")',
         'and not phase.startswith("frontier.layer5.")')
    edit(observer, 'phase == "frontier.layer4.out_projection" and end - begin == 32',
         'phase == "frontier.layer5.out_projection" and end - begin == 32')
    edit(observer, 'f"gdn4-prefill-proj-rank-{rank}-step-{next_step:03}.pt"',
         'f"gdn5-prefill-proj-rank-{rank}-step-{next_step:03}.pt"')
    edit(observer, '".layers.2.linear_attn", ".layers.4.linear_attn")):',
         '".layers.2.linear_attn", ".layers.4.linear_attn", ".layers.5.linear_attn")):')
    edit("target/linear.py", '                retain_prefill_projection_weight(self.weight)\n', '')
    anchor = '            observe_target_layer("gdn5.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_prefill_decoder_boundary,
                retain_prefill_projection_weight,
            )

            layer = get_forward_context().no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                retain_prefill_projection_weight(self.weight)
                observe_prefill_decoder_boundary(layer, "frontier.layer5.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
    recurrent = """            if self.prefix.endswith(".layers.4.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="frontier.layer4.recurrent", output=core_attn_out_non_spec,
                )
"""
    edit("target/qwen_gdn_linear_attn.py", recurrent, recurrent.replace("layer4", "layer5")
         .replace(".layers.4.", ".layers.5."))
    for phase, tensor in (("attention_input", "block_input"), ("attention_result", "attn_out"),
                          ("mlp_input", "block_input"), ("mlp_result", "mlp_out")):
        anchor = f'            observe_target_layer("layer5.{phase}", {tensor})'
        edit("target/qwen4-model.py", anchor, anchor +
             f'\n            observe_prefill_decoder_boundary(self.linear_attn, '
             f'"frontier.layer5.{phase}", hidden={tensor})')
elif sys.argv[3:] == ["--coalescing-prefill-family-rejection-receipt"]:
    anchor = '        raise ValueError("shared live prefill projection disagrees with the independent CPU certificate")'
    edit("gate/radiance_grouped_observer.py", anchor, """        cpu = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(32, 2048)
        actual = calculated.cpu().view(torch.uint16)
        expected = cpu.view(torch.uint16)
        difference = actual != expected
        with (root / f"prefill-family-rejection-block-{block}-rank-{rank}-step-{step:03}.json").open("x") as stream:
            json.dump(dict(block=block, rank=rank, step=step, workspace_bytes=workspace,
                           live_sha256=digest(calculated), reference_sha256=cell["exact_sha256"],
                           mismatches_per_row=difference.sum(dim=1).tolist(),
                           nonfinite_words=int((~torch.isfinite(calculated)).sum().item()),
                           differing_words=[
                               dict(row=int(i), column=int(j), actual=int(actual.numpy()[i, j]),
                                    expected=int(expected.numpy()[i, j]))
                               for i, j in torch.nonzero(difference).tolist()[:32]
                           ]), stream)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--coalescing-prefill-family-full-range":
    native = Path(sys.argv[4])
    mount = ' -v "$context/../gate/successor_gdn_staged_holdout.py:'
    for name in ("bf16_full_range_oracle.py", "bf16_integer_decode.py", "bf16_integer_tiles.py",
                 "invariant_bf16_screen.py"):
        destination = new / "gate" / name
        shutil.copy2(native / name, destination)
        records.append(destination)
        edit("target/launch.sh", mount,
             f' -v "$context/../gate/{name}:/usr/local/lib/python3.14/dist-packages/{name}:ro" '
             + chr(92) + "\n" + mount)
    path = "gate/radiance_grouped_observer.py"
    edit(path, """    result = plan.run(inputs.contiguous())
    end.record()
    return result, start, end, plan.workspace_bytes, created""", """    from bf16_full_range_oracle import repair_rejected_cells

    contiguous = inputs.contiguous()
    result = plan.run(contiguous)
    # Bound the eager research fallback independently of the staged queue.
    repaired = repair_rejected_cells(contiguous, weight, result, capacity=128)
    end.record()
    return result, start, end, plan.workspace_bytes, created, repaired""")
    edit(path, "calculated, begin, done, workspace, created = compute_prefill_gdn_output",
         "calculated, begin, done, workspace, created, repaired = compute_prefill_gdn_output")
    edit(path, "created_workspace=created, gpu_ms=begin.elapsed_time(done)",
         "created_workspace=created, full_range_repaired_cells=repaired, gpu_ms=begin.elapsed_time(done)")
elif sys.argv[3:] == ["--coalescing-prefill-family-extended"]:
    anchor = """        descriptor = Descriptor(CertifiedArithmetic.STAGED, 2048, 2048,
                                fallback_capacity=32 * 2048 // 8)"""
    edit("gate/radiance_grouped_observer.py", anchor, """        descriptor = Descriptor(CertifiedArithmetic.STAGED, 2048, 2048,
                                fallback_capacity=32 * 2048 // 8, extend_fallback=True)""")
elif sys.argv[3:] == ["--coalescing-block-two-qkvz-state"]:
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def capture_dictionary_ple(")
    end = source.index("\n\ndef ", start)
    capture = source[start:end].replace("capture_dictionary_ple", "capture_coalescing_gdn2_qkvz"
              ).replace("_DICTIONARY_PLE_FRAMES", "_COALESCING_GDN2_FRAMES"
              ).replace("10240", "6144").replace('f"kv-{step:03}"', 'f"qkvz-{step:03}"'
              ).replace("C# PLE K/V", "Block 2 packed QKVZ")
    capture = capture.replace("    source, stock =", '    observe_target_layer("gdn.qkvz_input", inputs)\n'
                              '    observe_target_layer("gdn.qkvz_stock", output)\n'
                              '    source, stock =')
    anchor = "def observe_target_verifier("
    edit(path, anchor, "_COALESCING_GDN2_FRAMES = {}\n\n\n" + capture + "\n\n\n" + anchor)
    anchor = "    _drain_gdn_entries(root)"
    edit(path, anchor, anchor + """
    if (root / "target-gdn-two").is_file():
        _drain_successor_projection_frames(
            root, "heldout-gdn2", _COALESCING_GDN2_FRAMES, {"qkvz-003", "qkvz-006", "qkvz-012", "qkvz-021"},
        )""")
    prior_marker = new / "observer/panel-1/target-gdn1-followup"
    marker = prior_marker.with_name("target-gdn-two")
    prior_marker.rename(marker)
    records[records.index(prior_marker)] = marker
    edit("gate/run_resident_panels.py", '"target-gdn1-followup"', '"target-gdn-two"')
    for ba, inputs, output, indent in (
        ("projected_states_ba", "hidden_states", "projected_states_qkvz", " " * 12),
        ("ba", "qkvz_in", "mixed_qkvz", " " * 8),
    ):
        tap = f'{indent}    observe_target_layer("gdn0.ba_raw", {ba})'
        edit("target/qwen_gdn_linear_attn.py", tap, tap + f"""
{indent}if self.prefix.endswith(".layers.2.linear_attn"):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_coalescing_gdn2_qkvz

{indent}    capture_coalescing_gdn2_qkvz({inputs}, self.in_proj_qkvz.weight, {output})
""")
elif sys.argv[3:] == ["--dictionary-block-two-qkvz"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "_DICTIONARY_MLP1_FRAMES = {}"
    edit(path, anchor, anchor + '\n_DICTIONARY_GDN2_FRAMES = {}')
    anchor = "def observe_dictionary_mlp1_projection(kind, inputs, weight, output):"
    edit(path, anchor, """def observe_dictionary_mlp1_projection(kind, inputs, weight, output):
    _capture_dictionary_projection(kind, inputs, weight, output,
                                   _DICTIONARY_MLP_PROJECTIONS[kind], _DICTIONARY_MLP1_FRAMES)


def capture_dictionary_gdn2_qkvz(inputs, weight, output):
    observe_target_layer("gdn.qkvz_input", inputs)
    observe_target_layer("gdn.qkvz_stock", output)
    _capture_dictionary_projection("qkvz", inputs, weight, output, (2048, 6144), _DICTIONARY_GDN2_FRAMES)


def _capture_dictionary_projection(kind, inputs, weight, output, shape, frames):""")
    edit(path, 'width, columns = _DICTIONARY_MLP_PROJECTIONS[kind]', 'width, columns = shape')
    edit(path, 'if (name in _DICTIONARY_MLP1_FRAMES', 'if (name in frames')
    edit(path, '_DICTIONARY_MLP1_FRAMES[name] = (record', 'frames[name] = (record')
    anchor = '    _drain_gdn_entries(root)\n'
    edit(path, anchor, anchor + """    if (root / "dictionary-placement.manifest").is_file():
        _drain_successor_projection_frames(
            root, "heldout-gdn2", _DICTIONARY_GDN2_FRAMES,
            {f"qkvz-{step:03}" for step in _DICTIONARY_PLACEMENTS},
        )
""")
    path = "target/qwen_gdn_linear_attn.py"
    for ba, inputs, output, indent in (
        ("projected_states_ba", "hidden_states", "projected_states_qkvz", " " * 12),
        ("ba", "qkvz_in", "mixed_qkvz", " " * 8),
    ):
        tap = f'{indent}    observe_target_layer("gdn0.ba_raw", {ba})'
        edit(path, tap, tap + f"""
{indent}if self.prefix.endswith(".layers.2.linear_attn"):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn2_qkvz

{indent}    capture_dictionary_gdn2_qkvz({inputs}, self.in_proj_qkvz.weight, {output})
""")
elif sys.argv[3:] == ["--dictionary-block-twelve-hc-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_HC8_STREAMED = {}', '_DICTIONARY_HC8_STREAMED = {}\n_DICTIONARY_HC12_STREAMED = {}')
    edit(path, '    if family == "hc8":\n        shapes = {"down": (8192, 272)}',
         '    if family in ("hc8", "hc12"):\n        shapes = {"down": (8192, 272)}')
    anchor = '    if family == "hc8":\n        registry, limit = _DICTIONARY_HC8_STREAMED, 4'
    edit(path, anchor, anchor + '\n    if family == "hc12":\n        registry, limit = _DICTIONARY_HC12_STREAMED, 4')
    edit(path, '    if family == "hc8":\n        max_frame_bytes = 4 * (8192 + 272) * 2',
         '    if family in ("hc8", "hc12"):\n        max_frame_bytes = 4 * (8192 + 272) * 2')
    anchor = '                observe_target_layer(block2_site + "down_packed", down_and_injection)'
    edit("target/hyperconnection.py", anchor, anchor + """
                if block2_site == "mlp_hc12.":
                    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                    capture_dictionary_mlp6(
                        "down", xn, self.input_mix_weight_down_block_inject.weight,
                        down_and_injection, family="hc12")""")
elif len(sys.argv) == 6 and sys.argv[3] in (
        "--dictionary-block-ten-qkvz-apply", "--dictionary-block-ten-output-apply",
        "--dictionary-block-twelve-qkvz-apply", "--dictionary-block-twelve-output-apply",
        "--dictionary-block-thirteen-qkvz-apply", "--dictionary-block-thirteen-output-apply",
        "--dictionary-block-fourteen-qkvz-apply"):
    writer_plan, reader_plan = map(Path, sys.argv[4:])
    output = sys.argv[3].endswith("-output-apply")
    scope = (
        [(writer_plan, "writer-gdn10-out", 1, [44, 45])]
        + [(reader_plan, "block10-out", rank, [46, 47, 48, 49]) for rank in (0, 1)]
        if output else [
            (source, family, rank, positions)
            for rank in (0, 1)
            for source, family, positions in (
                (writer_plan, "writer-gdn10", [45]), (reader_plan, "block10-qkvz", [46, 47, 48, 49]))
        ]
    )
    layer = {"ten": 10, "twelve": 12, "thirteen": 13, "fourteen": 14}[sys.argv[3].removeprefix("--dictionary-block-").split("-", 1)[0]]
    if layer == 12 and output:
        scope = [(reader_plan, "block12-out", rank, [46, 47, 48, 49]) for rank in (0, 1)]
    elif layer == 13 and output:
        scope = [(writer_plan, "writer-gdn13-out", 0, [44, 45])]
        scope += [(reader_plan, "block13-out", rank, [46, 47, 48, 49]) for rank in (0, 1)]
    elif layer == 14:
        scope = [(writer_plan, "writer-gdn14", 0, [44])]
        scope += [(reader_plan, "block14-qkvz", rank, [46, 47, 48, 49]) for rank in (0, 1)]
    elif layer in (12, 13):
        rank_zero_positions = [44] if layer == 12 else [44, 45]
        scope = [
            (source, family, rank, positions)
            for rank in (0, 1)
            for source, family, positions in (
                (writer_plan, f"writer-gdn{layer}", rank_zero_positions if rank == 0 else [45]),
                (reader_plan, f"block{layer}-qkvz", [46, 47, 48, 49]))
        ]
    width = 2048 if output else 6144
    names = []
    for source, family, rank, positions in scope:
        prefix = f"{family}-rank{rank}"
        manifest = (source / f"{prefix}.manifest").read_bytes()
        raw = (source / f"{prefix}.raw").read_bytes()
        cell = json.loads(manifest)
        if (len(manifest) > 4096 or len(raw) != len(positions) * width * 2
                or (cell["rank"], cell["positions"]) != (rank, positions)
                or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
            raise ValueError("Block 10 projection payload differs from its certified scope")
        for suffix, payload in (("manifest", manifest), ("raw", raw),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with destination.open("xb") as stream:
                stream.write(payload)
            destination.chmod(0o600)
            os.chown(destination, *owner)
            records.append(destination)
            names.append(destination.name)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    if output and layer == 12:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(12, "qkvz")):', '(12, "qkvz"), (12, "out")):')
        edit(path, '"layer12.", "gdn12.", "successor.layer12.qkvz_raw"',
             '"layer12.", "gdn12.", "mlp_hc12.", "mlp12.", "successor.layer12.qkvz_raw"')
        anchor = '                output_parallel = replay_gdn_output_reference(12, input_parallel, output_parallel)'
        edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                output_parallel = apply_dictionary_gdn5_qkvz(
                    input_parallel, self.weight, output_parallel, layer=12, kind="out")
                observe_target_layer("gdn12.out_effective", output_parallel)""")
        edit("target/hyperconnection.py", 'for layer in (2, 3, 4, 5, 6, 8, 9) for branch in ("attn", "mlp")\n             if layer not in (8, 9) or branch == "mlp"',
             'for layer in (2, 3, 4, 5, 6, 8, 9, 12) for branch in ("attn", "mlp")\n             if layer not in (8, 9, 12) or branch == "mlp"')
        anchor = '        if prefix.endswith(".layers.9.mlp"):'
        edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.12.mlp"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def reader_mlp_tap(site, *, operands=False):
                def capture(_module, args, output):
                    tensor = output[0] if isinstance(output, tuple) else output
                    if operands:
                        observe_target_layer(f"mlp12.{site}.input", args[0])
                    target = f"mlp12.{site}.output" if operands else f"mlp12.{site}"
                    observe_target_layer(target, tensor)
                return capture

            self.gate.register_forward_hook(reader_mlp_tap("router"))
            self.experts.register_forward_hook(reader_mlp_tap("experts"))
            if self.shared_expert is not None:
                self.shared_expert.register_forward_hook(reader_mlp_tap("shared"))
                self.shared_expert.gate_up_proj.register_forward_hook(reader_mlp_tap("gate-up", operands=True))
                self.shared_expert.down_proj.register_forward_hook(reader_mlp_tap("down", operands=True))
                self.shared_expert.expert_gate.register_forward_hook(reader_mlp_tap("gate", operands=True))
""" + anchor)
    elif output and layer == 13:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(13, "qkvz")):', '(13, "qkvz"), (13, "out")):')
        edit(path, '("writer-gdn9-out", "writer-mlp9") and rank != 0',
             '("writer-gdn9-out", "writer-mlp9", "writer-gdn13-out") and rank != 0')
        edit(path, '"writer-gdn13": (6144, "qkvz")}[family]',
             '"writer-gdn13": (6144, "qkvz"), "writer-gdn13-out": (2048, "out")}[family]')
        edit(path, '_WRITER_FRONTIER_SITES = {', '_WRITER_FRONTIER_SITES = {\n    "gdn13.out_effective",')
        edit(path, '"gdn13.", "successor.layer13.",',
             '"gdn13.", "successor.layer13.", "mlp13.",')
        anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn13-out")'
        edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    apply_dictionary_gdn5_qkvz, apply_dictionary_writer_gdn5,
                )

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-gdn13-out")
                output_parallel = apply_dictionary_gdn5_qkvz(
                    input_parallel, self.weight, output_parallel, layer=13, kind="out")
                observe_target_layer("gdn13.out_effective", output_parallel)""")
        anchor = '        if prefix.endswith(".layers.9.mlp"):'
        edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.13.mlp"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            def reader_mlp_tap(site, *, operands=False):
                def capture(_module, args, output):
                    tensor = output[0] if isinstance(output, tuple) else output
                    if operands:
                        observe_target_layer(f"mlp13.{site}.input", args[0])
                    target = f"mlp13.{site}.output" if operands else f"mlp13.{site}"
                    observe_target_layer(target, tensor)
                return capture

            self.gate.register_forward_hook(reader_mlp_tap("router"))
            self.experts.register_forward_hook(reader_mlp_tap("experts"))
            if self.shared_expert is not None:
                self.shared_expert.register_forward_hook(reader_mlp_tap("shared"))
                self.shared_expert.gate_up_proj.register_forward_hook(reader_mlp_tap("gate-up", operands=True))
                self.shared_expert.down_proj.register_forward_hook(reader_mlp_tap("down", operands=True))
                self.shared_expert.expert_gate.register_forward_hook(reader_mlp_tap("gate", operands=True))
""" + anchor)
    elif output:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(10, "qkvz")):', '(10, "qkvz"), (10, "out")):')
        edit(path, '(family == "writer-gdn6" and rank != 1)',
             '(family in ("writer-gdn6", "writer-gdn10-out") and rank != 1)')
        edit(path, '"writer-gdn10": (6144, "qkvz")}[family]',
             '"writer-gdn10": (6144, "qkvz"), "writer-gdn10-out": (2048, "out")}[family]')
        edit(path, '_WRITER_FRONTIER_SITES = {', '_WRITER_FRONTIER_SITES = {\n    "gdn10.out_effective",')
        anchor = '                output_parallel = replay_gdn_output_reference(10, input_parallel, output_parallel)'
        edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    apply_dictionary_gdn5_qkvz, apply_dictionary_writer_gdn5,
                )

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-gdn10-out")
                output_parallel = apply_dictionary_gdn5_qkvz(
                    input_parallel, self.weight, output_parallel, layer=10, kind="out")
                observe_target_layer("gdn10.out_effective", output_parallel)""")
    else:
        path = "gate/radiance_grouped_observer.py"
        if layer == 10:
            edit(path, '(9, "qkvz")):', '(9, "qkvz"), (10, "qkvz")):')
            edit(path, '"layer10.", "gdn10.", "qsa10.", "layer11."',
                 '"layer10.", "gdn10.", "successor.layer10.qkvz_raw", "successor.layer10.qkvz_effective", "qsa10.", "layer11."')
            edit(path, '"writer-mlp9": (512, "gate-up")}[family]',
                 '"writer-mlp9": (512, "gate-up"), "writer-gdn10": (6144, "qkvz")}[family]')
        elif layer == 12:
            edit(path, '(10, "out")):', '(10, "out"), (12, "qkvz")):')
            edit(path, '"writer-gdn10-out": (2048, "out")}[family]',
                 '"writer-gdn10-out": (2048, "out"), "writer-gdn12": (6144, "qkvz")}[family]')
        elif layer == 13:
            edit(path, '(12, "hc-down")):', '(12, "hc-down"), (13, "qkvz")):')
            edit(path, '"writer-gdn12": (6144, "qkvz")}[family]',
                 '"writer-gdn12": (6144, "qkvz"), "writer-gdn13": (6144, "qkvz")}[family]')
            edit(path, 'and layer.prefix.endswith((".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn"))):',
                 'and layer.prefix.endswith((".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn", ".layers.13.linear_attn"))):')
        else:
            edit(path, '(13, "out")):', '(13, "out"), (14, "qkvz")):')
            edit(path, '"writer-gdn13-out": (2048, "out")}[family]',
                 '"writer-gdn13-out": (2048, "out"), "writer-gdn14": (6144, "qkvz")}[family]')
            edit(path, '("writer-gdn9-out", "writer-mlp9", "writer-gdn13-out") and rank != 0',
                 '("writer-gdn9-out", "writer-mlp9", "writer-gdn13-out", "writer-gdn14") and rank != 0')
        anchor = f'                observe_target_layer("successor.layer{layer}.qkvz_effective", projected_states_qkvz)'
        edit("target/qwen_gdn_linear_attn.py", anchor, f"""
                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    apply_dictionary_gdn5_qkvz, apply_dictionary_writer_gdn5,
                )

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn{layer}")
                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer={layer})
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-ten-projection-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN9_STREAMED = {}',
         '_DICTIONARY_GDN9_STREAMED = {}\n_DICTIONARY_GDN10_STREAMED = {}\n_DICTIONARY_GDN10_WRITERS = set()')
    edit(path, '"writer-gdn9-out", "writer-mlp9")\n    if writer:',
         '"writer-gdn9-out", "writer-mlp9", "writer-gdn10", "writer-gdn10-out")\n    if writer:')
    anchor = '    if family == "gdn9":\n        shapes = {"qkvz": (2048, 6144), "out": (2048, 2048)}'
    edit(path, anchor, anchor + """
    if family in ("gdn10", "writer-gdn10", "writer-gdn10-out"):
        shapes = {"qkvz": (2048, 6144), "out": (2048, 2048)}""")
    anchor = '    if family == "gdn9":\n        registry, limit = _DICTIONARY_GDN9_STREAMED, 8'
    edit(path, anchor, anchor + '\n    if family == "gdn10":\n        registry, limit = _DICTIONARY_GDN10_STREAMED, 8')
    edit(path, 'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9")',
         'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10")')
    anchor = '        writer_limit = 4 if family in ("writer-gdn9-out", "writer-mlp9") else 20'
    edit(path, anchor, anchor + """
        if family in ("writer-gdn10", "writer-gdn10-out"):
            writer_frames, writer_limit = _DICTIONARY_GDN10_WRITERS, 8""")
    anchor = '"gdn9.projection_input", "gdn9.writer_out_effective", "successor.layer10.qkvz_input"'
    edit(path, anchor, '"gdn10.projection_input", ' + anchor)
    anchor = '                observe_target_layer("successor.layer10.qkvz_raw", projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn10")
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn10")""")
    anchor = '                capture_gdn_operands(10, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("gdn10.projection_input", input_parallel)
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn10")
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn10-out")""")
elif sys.argv[3:] == ["--dictionary-block-twelve-projection-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN10_STREAMED = {}',
         '_DICTIONARY_GDN10_STREAMED = {}\n_DICTIONARY_GDN12_STREAMED = {}\n_DICTIONARY_GDN12_WRITERS = set()')
    edit(path, '"writer-gdn10", "writer-gdn10-out")\n    if writer:',
         '"writer-gdn10", "writer-gdn10-out", "writer-gdn12", "writer-gdn12-out")\n    if writer:')
    edit(path, 'if family in ("gdn10", "writer-gdn10", "writer-gdn10-out"):',
         'if family in ("gdn10", "writer-gdn10", "writer-gdn10-out", "gdn12", "writer-gdn12", "writer-gdn12-out"):')
    anchor = '    if family == "gdn10":\n        registry, limit = _DICTIONARY_GDN10_STREAMED, 8'
    edit(path, anchor, anchor + '\n    if family == "gdn12":\n        registry, limit = _DICTIONARY_GDN12_STREAMED, 8')
    edit(path, 'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10")',
         'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10", "gdn12")')
    anchor = '            writer_frames, writer_limit = _DICTIONARY_GDN10_WRITERS, 8'
    edit(path, anchor, anchor + """
        if family in ("writer-gdn12", "writer-gdn12-out"):
            writer_frames, writer_limit = _DICTIONARY_GDN12_WRITERS, 8""")
    edit(path, '_WRITER_FRONTIER_SITES = {', """_WRITER_FRONTIER_SITES = {
    "gdn12.projection_input", "successor.layer12.qkvz_input", "successor.layer12.qkvz_raw",
""".rstrip())
    edit(path, '"layer12.", "gdn12.", "qsa12."',
         '"layer12.", "gdn12.", "successor.layer12.qkvz_raw", "successor.layer12.qkvz_effective", "qsa12."')
    anchor = '                observe_target_layer("successor.layer12.qkvz_raw", projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn12")
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn12")""")
    anchor = '                capture_gdn_operands(12, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("gdn12.projection_input", input_parallel)
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn12")
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn12-out")""")
elif sys.argv[3:] == ["--dictionary-block-thirteen-projection-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN12_STREAMED = {}',
         '_DICTIONARY_GDN12_STREAMED = {}\n_DICTIONARY_GDN13_STREAMED = {}\n_DICTIONARY_GDN13_WRITERS = set()')
    edit(path, '"writer-gdn12", "writer-gdn12-out")\n    if writer:',
         '"writer-gdn12", "writer-gdn12-out", "writer-gdn13", "writer-gdn13-out")\n    if writer:')
    edit(path, '"writer-gdn12", "writer-gdn12-out"):\n        shapes',
         '"writer-gdn12", "writer-gdn12-out", "gdn13", "writer-gdn13", "writer-gdn13-out"):\n        shapes')
    anchor = '    if family == "gdn12":\n        registry, limit = _DICTIONARY_GDN12_STREAMED, 8'
    edit(path, anchor, anchor + '\n    if family == "gdn13":\n        registry, limit = _DICTIONARY_GDN13_STREAMED, 8')
    edit(path, 'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10", "gdn12")',
         'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10", "gdn12", "gdn13")')
    anchor = '            writer_frames, writer_limit = _DICTIONARY_GDN12_WRITERS, 8'
    edit(path, anchor, anchor + """
        if family in ("writer-gdn13", "writer-gdn13-out"):
            writer_frames, writer_limit = _DICTIONARY_GDN13_WRITERS, 8""")
    edit(path, '_WRITER_FRONTIER_SITES = {', """_WRITER_FRONTIER_SITES = {
    "gdn13.projection_input", "successor.layer13.qkvz_input", "successor.layer13.qkvz_raw",
    *(f"writer.exit.{layer:02d}.block" for layer in (13, 14)),
    *(f"layer{layer}.{kind}" for layer in (13, 14) for kind in ("input", "attention_input", "attention_result", "mlp_input", "mlp_result")),
    *(f"gdn13.{kind}" for kind in ("qkv", "conv", "recurrent", "normalized", "out_local", "out_reduced")),
""".rstrip())
    edit(path, '"successor.layer12.qkvz_effective", "qsa12."',
         '"successor.layer12.qkvz_effective", "qsa12.", "layer13.", "gdn13.", "successor.layer13.", '
         '"attn_hc13.", "mlp_hc13.", "layer14.", "gdn14."')
    edit("target/qwen4-model.py", '            if layer_idx < 13:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier',
         '            if layer_idx < 15:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier')
    edit("target/hyperconnection.py", 'for layer in (2, 3, 4, 5, 6, 8, 9, 12) for branch',
         'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13) for branch')
    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    anchor = '(".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn")'
    if source.count(anchor) != 4:
        raise ValueError("Block 13 state lineage anchors changed")
    edit(path, source, source.replace(anchor, '(".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn", ".layers.13.linear_attn")'))
    anchor = '                observe_target_layer("successor.layer13.qkvz_raw", projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn13")
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn13")""")
    anchor = '                capture_gdn_operands(13, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("gdn13.projection_input", input_parallel)
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn13")
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn13-out")""")
elif sys.argv[3:] == ["--dictionary-block-fourteen-projection-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN13_STREAMED = {}',
         '_DICTIONARY_GDN13_STREAMED = {}\n_DICTIONARY_GDN14_STREAMED = {}\n_DICTIONARY_GDN14_WRITERS = set()')
    edit(path, '"writer-gdn13", "writer-gdn13-out")\n    if writer:',
         '"writer-gdn13", "writer-gdn13-out", "writer-gdn14", "writer-gdn14-out")\n    if writer:')
    edit(path, '"writer-gdn13", "writer-gdn13-out"):\n        shapes',
         '"writer-gdn13", "writer-gdn13-out", "gdn14", "writer-gdn14", "writer-gdn14-out"):\n        shapes')
    anchor = '    if family == "gdn13":\n        registry, limit = _DICTIONARY_GDN13_STREAMED, 8'
    edit(path, anchor, anchor + '\n    if family == "gdn14":\n        registry, limit = _DICTIONARY_GDN14_STREAMED, 8')
    edit(path, 'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10", "gdn12", "gdn13")',
         'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10", "gdn12", "gdn13", "gdn14")')
    anchor = '            writer_frames, writer_limit = _DICTIONARY_GDN13_WRITERS, 8'
    edit(path, anchor, anchor + """
        if family in ("writer-gdn14", "writer-gdn14-out"):
            writer_frames, writer_limit = _DICTIONARY_GDN14_WRITERS, 8""")
    edit(path, '_WRITER_FRONTIER_SITES = {', """_WRITER_FRONTIER_SITES = {
    "gdn14.projection_input", "successor.layer14.qkvz_input", "successor.layer14.qkvz_raw",
    "writer.exit.15.block",
    *(f"layer15.{kind}" for kind in ("input", "attention_input", "attention_result", "mlp_input", "mlp_result")),
    *(f"gdn14.{kind}" for kind in ("qkv", "conv", "recurrent", "normalized", "out_local", "out_reduced")),
""".rstrip())
    edit(path, '"layer14.", "gdn14."))):',
         '"layer14.", "gdn14.", "successor.layer14.", "attn_hc14.", "mlp_hc14.", "layer15.", "qsa15.", "layer17.", "gdn17.", "layer16.", "gdn16.", "block16gdn.", "successor.layer16.", "layer19.", "qsa19."))):')
    suffixes = '(".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn", ".layers.13.linear_attn")'
    expanded = suffixes[:-1] + ', ".layers.14.linear_attn")'
    edit(path, f"and layer.prefix.endswith({suffixes})):", f"and layer.prefix.endswith({expanded})):")
    edit("target/qwen4-model.py", '            if layer_idx < 15:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier',
         '            if layer_idx < 16:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier')
    edit("target/hyperconnection.py", 'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13) for branch',
         'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13, 14) for branch')
    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    if source.count(suffixes) != 4:
        raise ValueError("Block 14 state lineage anchors changed")
    edit(path, source, source.replace(suffixes, expanded))
    anchor = '                observe_target_layer("successor.layer14.qkvz_raw", projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn14")
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn14")""")
    anchor = '                capture_gdn_operands(14, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("gdn14.projection_input", input_parallel)
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn14")
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn14-out")""")
elif (sys.argv[3:] == ["--dictionary-block-fifteen-sixteen-lineage"]
      or (len(sys.argv) in (5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21, 23) and sys.argv[3] == "--dictionary-block-fifteen-writer-qkv-apply")):
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN14_STREAMED = {}',
         '_DICTIONARY_GDN14_STREAMED = {}\n_DICTIONARY_GDN16_STREAMED = {}\n_DICTIONARY_15_16_WRITERS = set()')
    edit(path, '"writer-gdn14", "writer-gdn14-out")\n    if writer:',
         '"writer-gdn14", "writer-gdn14-out", "writer-qsa15", "writer-qsa15-out", "writer-gdn16", "writer-gdn16-out")\n    if writer:')
    edit(path, '"writer-gdn14", "writer-gdn14-out"):\n        shapes',
         '"writer-gdn14", "writer-gdn14-out", "gdn16", "writer-gdn16", "writer-gdn16-out"):\n        shapes')
    anchor = '    if family == "gdn14":\n        registry, limit = _DICTIONARY_GDN14_STREAMED, 8'
    edit(path, anchor, anchor + '\n    if family == "gdn16":\n        registry, limit = _DICTIONARY_GDN16_STREAMED, 8')
    edit(path, 'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10", "gdn12", "gdn13", "gdn14")',
         'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9", "gdn10", "gdn12", "gdn13", "gdn14", "gdn16")')
    anchor = '            writer_frames, writer_limit = _DICTIONARY_GDN14_WRITERS, 8'
    edit(path, anchor, anchor + """
        if family in ("writer-qsa15", "writer-qsa15-out", "writer-gdn16", "writer-gdn16-out"):
            writer_frames, writer_limit = _DICTIONARY_15_16_WRITERS, 16""")
    edit(path, '_WRITER_FRONTIER_SITES = {', """_WRITER_FRONTIER_SITES = {
    "writer.exit.16.block", "successor.layer16.qkvz_input", "successor.layer16.qkvz_raw",
    *(f"qsa15.{kind}" for kind in ("input", "raw-qkv", "main-query", "selected", "attention-result",
                                   "projection-input", "out_local", "out_reduced")),
    *(f"gdn16.{kind}" for kind in ("qkv", "a", "b", "conv", "recurrent", "z", "normalized",
                                   "out_local", "out_reduced")),
""".rstrip())
    edit(path, '"layer15.", "qsa15.", "layer17.", "gdn17.", "layer16.", "gdn16.", "block16gdn.", "successor.layer16.", "layer19.", "qsa19."))):', '"layer15.", "qsa15.", "successor.layer16.", "gdn16."))):')
    suffixes = '(".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn", ".layers.13.linear_attn", ".layers.14.linear_attn")'
    expanded = suffixes[:-1] + ', ".layers.16.linear_attn")'
    edit(path, f"and layer.prefix.endswith({suffixes})):", f"and layer.prefix.endswith({expanded})):")
    edit("target/qwen4-model.py", '            if layer_idx < 16:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier',
         '            if layer_idx < 17:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier')
    path = "target/qwen_gdn_linear_attn.py"
    source = (new / path).read_text()
    if source.count(suffixes) != 4:
        raise ValueError("Block 16 state lineage anchors changed")
    edit(path, source, source.replace(suffixes, expanded))
    source = (new / path).read_text()
    start = source.index("        trace_pure_spec = (")
    end = source.index("        # 1.1: Process the multi-query part", start)
    pure_spec = source[start:end]
    if pure_spec.count("'.layers.14.linear_attn'") != 1:
        raise ValueError("Block 16 pure-spec descriptor anchor changed")
    anchor = '                site_prefix = "gdn14."'
    if pure_spec.count(anchor) != 1:
        raise ValueError("Block 16 pure-spec site prefix anchor changed")
    edit(path, pure_spec, pure_spec.replace(
        "'.layers.14.linear_attn'", "'.layers.14.linear_attn', '.layers.16.linear_attn'"
    ).replace(anchor, anchor + '\n            if self.prefix.endswith(".layers.16.linear_attn"):\n'
                              '                site_prefix = "gdn16."'))
    anchor = '                observe_target_layer("successor.layer16.qkvz_raw", projected_states_qkvz)'
    edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn16")
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn16")""")
    anchor = '                capture_gdn_operands(16, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn16")
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn16-out")""")
    anchor = '                capture_successor_qsa15(input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-qsa15-out")""")
    anchor = '            capture_successor_qsa15(hidden_states, self.qkv_proj.weight, qkv, kind="qkv")'
    edit("target/qsa.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa15")""")
    if len(sys.argv) in (5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21, 23):
        scope = [(Path(sys.argv[4]), "writer-qsa15", 1, 4608, [44])]
        if len(sys.argv) >= 6:
            scope += [(Path(sys.argv[5]), "writer-gdn16", 0, 6144, [44, 45]),
                      (Path(sys.argv[5]), "writer-gdn16", 1, 6144, [44])]
        if len(sys.argv) >= 7:
            scope += [(Path(sys.argv[6]), "block16-qkvz", rank, 6144, [46, 47, 48, 49])
                      for rank in (0, 1)]
        if len(sys.argv) >= 8:
            scope.append((Path(sys.argv[7]), "block15-out", 1, 2048, [46, 47, 48, 49]))
        if len(sys.argv) >= 9:
            scope += [(Path(sys.argv[8]), "block17-qkvz", rank, 6144, [46, 47, 48, 49])
                      for rank in (0, 1)]
        if len(sys.argv) >= 10:
            scope += [(Path(sys.argv[9]), "writer-gdn17", 0, 6144, [45]),
                      (Path(sys.argv[9]), "writer-gdn17", 1, 6144, [44])]
        if len(sys.argv) in (12, 14, 16, 17, 19, 20, 21, 23):
            if len(sys.argv) >= 14 and sys.argv[13] != "--apply-recertified-block18":
                raise ValueError("Block 18 recertified application requires its explicit mode")
            positions = [44, 45] if len(sys.argv) >= 14 else [45]
            scope += [(Path(sys.argv[10]), "writer-gdn18", rank, 6144, positions) for rank in (0, 1)]
            scope += [(Path(sys.argv[11]), "block18-qkvz", rank, 6144, [46, 47, 48, 49])
                      for rank in (0, 1)]
        if len(sys.argv) >= 13:
            scope.append((Path(sys.argv[12]), "writer-gdn17-out", 1, 2048, [44]))
        if len(sys.argv) >= 16:
            scope.append((Path(sys.argv[14]), "writer-qsa19", 1, 4608, [44]))
            scope += [(Path(sys.argv[15]), "block19-qkv", rank, 4608, [46, 47, 48, 49])
                      for rank in (0, 1)]
        if len(sys.argv) >= 17:
            scope += [(Path(sys.argv[16]), "writer-qsa19-out", 0, 2048, [45]),
                      (Path(sys.argv[16]), "writer-qsa19-out", 1, 2048, [44, 45])]
        if len(sys.argv) == 19:
            scope.append((Path(sys.argv[17]), "writer-gdn21", 1, 6144, [45]))
            scope += [(Path(sys.argv[18]), "block21-qkvz", rank, 6144, [46, 47, 48, 49])
                      for rank in (0, 1)]
        if len(sys.argv) >= 20:
            scope.append((Path(sys.argv[19]), "writer-gdn20", 1, 6144, [44, 45]))
        if len(sys.argv) >= 21:
            scope += [(Path(sys.argv[20]), "writer-gdn20-out", 0, 2048, [44, 45]),
                      (Path(sys.argv[20]), "writer-gdn20-out", 1, 2048, [45])]
        if len(sys.argv) == 23:
            scope += [(Path(sys.argv[21]), "writer-gdn21", 0, 6144, [44]),
                      (Path(sys.argv[21]), "writer-gdn21", 1, 6144, [45])]
            scope += [(Path(sys.argv[22]), "block21-qkvz", rank, 6144, [46, 47, 48, 49])
                      for rank in (0, 1)]
        names = []
        for plan, family, rank, width, positions in scope:
            prefix = f"{family}-rank{rank}"
            manifest = (plan / f"{prefix}.manifest").read_bytes()
            raw = (plan / f"{prefix}.raw").read_bytes()
            cell = json.loads(manifest)
            if (len(manifest) > 4096 or len(raw) != len(positions) * width * 2
                    or (cell["rank"], cell["positions"]) != (rank, positions)
                    or (family.startswith("writer-") and (cell["family"], cell["width"]) != (family, width))
                    or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]):
                raise ValueError("Block 15/16 writer plan differs from its certified scope")
            for suffix, data in (("manifest", manifest), ("raw", raw),
                                 ("seal", hashlib.sha256(manifest).hexdigest().encode())):
                destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
                with destination.open("xb") as stream:
                    stream.write(data)
                destination.chmod(0o600)
                os.chown(destination, *owner)
                records.append(destination)
                names.append(destination.name)
        edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
             '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
        path = "gate/radiance_grouped_observer.py"
        edit(path, '    if (family == "writer-qsa7" and rank != 0)',
             '    if (family == "writer-qsa15" and rank != 1) or (family == "writer-qsa7" and rank != 0)')
        edit(path, '"writer-gdn14": (6144, "qkvz")}[family]',
             '"writer-gdn14": (6144, "qkvz"), "writer-qsa15": (4608, "qkv")}[family]')
        path = "target/qsa.py"
        anchor = '            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa15")'
        edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

            qkv = apply_dictionary_writer_gdn5(hidden_states, qkv, family="writer-qsa15")""")
        if len(sys.argv) >= 6:
            path = "gate/radiance_grouped_observer.py"
            edit(path, '"writer-qsa15": (4608, "qkv")}[family]',
                 '"writer-qsa15": (4608, "qkv"), "writer-gdn16": (6144, "qkvz")}[family]')
            path = "target/qwen_gdn_linear_attn.py"
            anchor = """                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn16")"""
            edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn16")""")
        if len(sys.argv) >= 7:
            path = "gate/radiance_grouped_observer.py"
            edit(path, '"successor.layer16.", "gdn16."))):',
                 '"successor.layer16.", "gdn16.", "layer16.", "mlp16.", "mlp_hc16.", "attn_hc16.", "mlp_hc15."))):')
            edit(path, '(14, "qkvz")):', '(14, "qkvz"), (16, "qkvz")):')
            edit(path, '_DICTIONARY_GDN16_STREAMED = {}',
                 '_DICTIONARY_GDN16_STREAMED = {}\n_DICTIONARY_QSA15_READER_STREAMED = {}')
            anchor = '        registry, limit = _DICTIONARY_GDN16_STREAMED, 8'
            edit(path, anchor, anchor + '\n    if family == "qsa15":\n'
                 '        registry, limit = _DICTIONARY_QSA15_READER_STREAMED, 4')
            path = "target/linear.py"
            anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-qsa15-out")'
            edit(path, anchor, anchor + '\n                capture_dictionary_mlp6('
                 '"out", input_parallel, self.weight, output_parallel, family="qsa15")')
            path = "target/hyperconnection.py"
            edit(path, 'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13, 14) for branch in',
                 'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13, 14, 15, 16) for branch in')
            edit(path, 'if layer not in (8, 9, 12) or branch == "mlp"',
                 'if layer not in (8, 9, 12, 15) or branch == "mlp"')
            path = "target/qwen4-model.py"
            anchor = '        if self.layer_idx == 16:\n            if prev_block_output is not None:'
            edit(path, anchor, '        if self.layer_idx == 16:\n'
                 '            observe_target_layer("layer16.residual_entry", hidden_states)\n'
                 '            if prev_block_output is not None:')
            path = "target/qwen_gdn_linear_attn.py"
            anchor = "                capture_gdn_operands(16, hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz)"
            edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=16)""")
        if len(sys.argv) >= 8:
            path = "gate/radiance_grouped_observer.py"
            edit(path, '(16, "qkvz")):', '(16, "qkvz"), (15, "out")):')
            edit(path, '"attn_hc16.", "mlp_hc15."))):',
                 '"attn_hc16.", "mlp_hc15.", "layer17.", "gdn17.", "attn_hc17.", "mlp_hc17."))):')
            edit(path, '_DICTIONARY_QSA15_READER_STREAMED = {}',
                 '_DICTIONARY_QSA15_READER_STREAMED = {}\n_DICTIONARY_GDN17_STREAMED = {}')
            anchor = '        registry, limit = _DICTIONARY_GDN16_STREAMED, 8'
            edit(path, anchor, anchor + '\n    if family == "gdn17":\n'
                 '        registry, limit = _DICTIONARY_GDN17_STREAMED, 8')
            edit(path, '"writer-gdn14-out", "gdn16", "writer-gdn16", "writer-gdn16-out"):\n        shapes',
                 '"writer-gdn14-out", "gdn16", "writer-gdn16", "writer-gdn16-out", "gdn17"):\n        shapes')
            edit(path, '"gdn14", "gdn16") else 56 * 1024', '"gdn14", "gdn16", "gdn17") else 56 * 1024')
            path = "target/hyperconnection.py"
            edit(path, 'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13, 14, 15, 16) for branch in',
                 'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13, 14, 15, 16, 17) for branch in')
            path = "target/qwen_gdn_linear_attn.py"
            anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(17, hidden_states, projected_states_qkvz)'
            edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    capture_dictionary_mlp6, observe_target_layer,
                )

                observe_target_layer("gdn17.qkvz_input", hidden_states)
                observe_target_layer("gdn17.qkvz_raw", projected_states_qkvz)
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn17")
""" + anchor)
            path = "gate/radiance_grouped_observer.py"
            anchor = '    stock_hash = digest(stock[start:stop])'
            edit(path, anchor, anchor + """
    if layer == 15 and kind == "out" and cell.get("changed_positions") != [49]:
        raise ValueError("Block 15 output plan must be isolated to position 49")""")
            anchor = '    if layer == 8 and kind == "hc-down" and (digest(result[start:start + 3])'
            edit(path, anchor, """    if layer == 15 and kind == "out" and (
            digest(result[start:start + 3]) != digest(stock[start:start + 3])):
        raise ValueError("Block 15 output correction changed another focal position")
""" + anchor)
            path = "target/linear.py"
            anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa15")'
            edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    _ACTIVE_PACKET, apply_dictionary_gdn5_qkvz,
                )

                if _ACTIVE_PACKET is not None and _ACTIVE_PACKET["rank"] == 1:
                    output_parallel = apply_dictionary_gdn5_qkvz(
                        input_parallel, self.weight, output_parallel, layer=15, kind="out")
                observe_target_layer("qsa15.out_effective", output_parallel)""")
        if len(sys.argv) >= 9:
            path = "gate/radiance_grouped_observer.py"
            edit(path, '(15, "out")):', '(15, "out"), (17, "qkvz")):')
            edit(path, '"writer-gdn16", "writer-gdn16-out")\n    if writer:',
                 '"writer-gdn16", "writer-gdn16-out", "writer-gdn17")\n    if writer:')
            edit(path, '"writer-gdn16-out", "gdn17"):\n        shapes',
                 '"writer-gdn16-out", "gdn17", "writer-gdn17"):\n        shapes')
            edit(path, '_DICTIONARY_GDN17_STREAMED = {}',
                 '_DICTIONARY_GDN17_STREAMED = {}\n_DICTIONARY_GDN17_WRITERS = set()')
            anchor = '            writer_frames, writer_limit = _DICTIONARY_15_16_WRITERS, 16'
            edit(path, anchor, anchor + '\n        if family == "writer-gdn17":\n'
                 '            writer_frames, writer_limit = _DICTIONARY_GDN17_WRITERS, 4')
            edit(path, '_WRITER_FRONTIER_SITES = {',
                 '_WRITER_FRONTIER_SITES = {\n    "gdn17.qkvz_input", "gdn17.qkvz_raw",')
            lineage_layers = expanded[:-1] + ', ".layers.17.linear_attn")'
            edit(path, f"and layer.prefix.endswith({expanded})):",
                 f"and layer.prefix.endswith({lineage_layers})):")
            path = "target/qwen_gdn_linear_attn.py"
            source = (new / path).read_text()
            if source.count(expanded) != 4:
                raise ValueError("Block 17 state lineage anchors changed")
            edit(path, source, source.replace(expanded, lineage_layers))
            anchor = """                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn17")"""
            edit(path, anchor, anchor + """
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn17")""")
            anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(17, hidden_states, projected_states_qkvz)'
            edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=17)
                observe_target_layer("gdn17.qkvz_effective", projected_states_qkvz)
""" + anchor)
        if len(sys.argv) >= 10:
            path = "gate/radiance_grouped_observer.py"
            edit(path, '"writer-gdn16": (6144, "qkvz")}[family]',
                 '"writer-gdn16": (6144, "qkvz"), "writer-gdn17": (6144, "qkvz")}[family]')
            edit(path, '"attn_hc17.", "mlp_hc17."))):',
                 '"attn_hc17.", "mlp_hc17.", "layer18.", "gdn18.", "attn_hc18.", "mlp_hc18."))):')
            edit(path, '"writer-gdn17")\n    if writer:',
                 '"writer-gdn17", "writer-gdn18")\n    if writer:')
            edit(path, '"gdn17", "writer-gdn17"):\n        shapes',
                 '"gdn17", "writer-gdn17", "gdn18", "writer-gdn18"):\n        shapes')
            edit(path, '_DICTIONARY_GDN17_WRITERS = set()',
                 '_DICTIONARY_GDN17_WRITERS = set()\n_DICTIONARY_GDN18_WRITERS = set()\n_DICTIONARY_GDN18_STREAMED = {}')
            anchor = '            writer_frames, writer_limit = _DICTIONARY_GDN17_WRITERS, 4'
            edit(path, anchor, anchor + '\n        if family == "writer-gdn18":\n'
                 '            writer_frames, writer_limit = _DICTIONARY_GDN18_WRITERS, 4')
            anchor = '        registry, limit = _DICTIONARY_GDN17_STREAMED, 8'
            edit(path, anchor, anchor + '\n    if family == "gdn18":\n'
                 '        registry, limit = _DICTIONARY_GDN18_STREAMED, 8')
            edit(path, '"gdn16", "gdn17") else 56 * 1024', '"gdn16", "gdn17", "gdn18") else 56 * 1024')
            edit(path, '_WRITER_FRONTIER_SITES = {',
                 '_WRITER_FRONTIER_SITES = {\n    "gdn18.qkvz_input", "gdn18.qkvz_raw",')
            lineage18 = lineage_layers[:-1] + ', ".layers.18.linear_attn")'
            edit(path, f"and layer.prefix.endswith({lineage_layers})):",
                 f"and layer.prefix.endswith({lineage18})):")
            path = "target/hyperconnection.py"
            edit(path, 'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13, 14, 15, 16, 17) for branch in',
                 'for layer in (2, 3, 4, 5, 6, 8, 9, 12, 13, 14, 15, 16, 17, 18) for branch in')
            path = "target/qwen_gdn_linear_attn.py"
            source = (new / path).read_text()
            if source.count(lineage_layers) != 4:
                raise ValueError("Block 18 state lineage anchors changed")
            edit(path, source, source.replace(lineage_layers, lineage18))
            anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(18, hidden_states, projected_states_qkvz)'
            edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    capture_dictionary_mlp6, observe_target_layer,
                )

                observe_target_layer("gdn18.qkvz_input", hidden_states)
                observe_target_layer("gdn18.qkvz_raw", projected_states_qkvz)
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn18")
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn18")
""" + anchor)
            anchor = """                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn17")"""
            edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn17")""")
        if len(sys.argv) >= 12:
            path = "gate/radiance_grouped_observer.py"
            edit(path, '"writer-gdn17", "writer-gdn18")\n    if writer:',
                 '"writer-gdn17", "writer-gdn18", "writer-gdn17-out")\n    if writer:')
            edit(path, '"gdn18", "writer-gdn18"):\n        shapes',
                 '"gdn18", "writer-gdn18", "writer-gdn17-out"):\n        shapes')
            edit(path, 'if family == "writer-gdn17":\n            writer_frames, writer_limit = _DICTIONARY_GDN17_WRITERS, 4',
                 'if family in ("writer-gdn17", "writer-gdn17-out"):\n'
                 '            writer_frames, writer_limit = _DICTIONARY_GDN17_WRITERS, 8')
            path = "target/linear.py"
            anchor = '                output_parallel = replay_gdn_output_reference(17, input_parallel, output_parallel)'
            edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("gdn17.out_input", input_parallel)
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn17-out")
""" + anchor)
            path = "gate/radiance_grouped_observer.py"
            edit(path, '_WRITER_FRONTIER_SITES = {', '_WRITER_FRONTIER_SITES = {\n    "gdn17.out_input",')
            edit(path, '"writer-gdn17": (6144, "qkvz")}[family]',
                 '"writer-gdn17": (6144, "qkvz"), "writer-gdn18": (6144, "qkvz")}[family]')
            edit(path, '(17, "qkvz")):', '(17, "qkvz"), (18, "qkvz")):')
            edit(path, '_WRITER_FRONTIER_SITES = {', """_WRITER_FRONTIER_SITES = {
    *(f"writer.exit.{layer:02d}.{kind}" for layer in (16, 17, 18)
      for kind in ("residual", "block", "injection")),
    *(f"{branch}_hc{layer}.{kind}" for layer in (16, 17, 18) for branch in ("attn", "mlp")
      for kind in ("residual_in", "block_in", "injection_in", "residual_out", "norm", "down_packed", "up")),
    *(f"gdn{layer}.{kind}" for layer in (16, 17, 18)
      for kind in ("conv", "recurrent", "normalized", "out_local", "out_reduced")),
""".rstrip())
            path = "target/qwen4-model.py"
            edit(path, '            if layer_idx < 17:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier',
                 '            if layer_idx < 19:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier')
            if len(sys.argv) >= 13:
                path = "gate/radiance_grouped_observer.py"
                edit(path, '"writer-gdn18": (6144, "qkvz")}[family]',
                     '"writer-gdn18": (6144, "qkvz"), "writer-gdn17-out": (2048, "out")}[family]')
                edit(path, '    if (family == "writer-qsa15" and rank != 1)',
                     '    if (family == "writer-gdn17-out" and rank != 1) or (family == "writer-qsa15" and rank != 1)')
                path = "target/linear.py"
                anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn17-out")'
                edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-gdn17-out")
                observe_target_layer("gdn17.out_effective", output_parallel)""")
            if len(sys.argv) >= 14:
                path = "gate/radiance_grouped_observer.py"
                edit(path, '"writer-gdn18", "writer-gdn17-out")\n    if writer:',
                     '"writer-gdn18", "writer-gdn17-out", "writer-qsa19", "writer-qsa19-out")\n    if writer:')
                edit(path, '_DICTIONARY_QSA15_READER_STREAMED = {}',
                     '_DICTIONARY_QSA15_READER_STREAMED = {}\n_DICTIONARY_QSA19_READER_STREAMED = {}\n_DICTIONARY_QSA19_WRITERS = set()')
                anchor = '        registry, limit = _DICTIONARY_QSA15_READER_STREAMED, 4'
                edit(path, anchor, anchor + '\n    if family == "qsa19":\n'
                     '        registry, limit = _DICTIONARY_QSA19_READER_STREAMED, 8')
                anchor = '            writer_frames, writer_limit = _DICTIONARY_GDN18_WRITERS, 4'
                edit(path, anchor, anchor + '\n        if family in ("writer-qsa19", "writer-qsa19-out"):\n'
                     '            writer_frames, writer_limit = _DICTIONARY_QSA19_WRITERS, 8')
                path = "target/qsa.py"
                anchor = '            qkv = replay_qsa19_qkv_reference(hidden_states, qkv)'
                edit(path, anchor, """            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            if self.qkv_proj.bias is None:
                capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="qsa19")
                capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa19")
""" + anchor)
                path = "target/linear.py"
                anchor = '            observe_target_layer("qsa19.out_local", output_parallel)'
                edit(path, anchor, anchor + """
            if bias_ is None:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa19")
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-qsa19-out")""")
                path = "gate/radiance_grouped_observer.py"
                anchor = '        raise ValueError("canonical QKV did not reproduce an unconsumed frozen placement and operands")'
                edit(path, anchor, """        candidates = [item for item in plan["arms"] if (item["slot"], item["rows"]) == (slot, rows)]
        with (root / f"dictionary-gdn4-reject-rank-{rank}-step-{packet['step']:03}.json").open("x") as stream:
            json.dump(dict(rank=rank, step=packet["step"], slot=slot, rows=rows, candidates=[
                dict(step=item["step"], consumed=(rank, item["step"]) in _DICTIONARY_GDN4_CANONICAL_ARMS,
                     input_matches=item["input_sha256"] == actual_input,
                     stock_matches=item["stock_qkv_sha256"] == actual_stock)
                for item in candidates]), stream)
""" + anchor)
                edit(path, '"attn_hc18.", "mlp_hc18."))):',
                     '"attn_hc18.", "mlp_hc18.", "qsa19.", "layer19.", "attn_hc19.", "mlp_hc19."))):')
                edit(path, '_WRITER_FRONTIER_SITES = {', """_WRITER_FRONTIER_SITES = {
    *(f"qsa19.{site}" for site in ("input", "raw-qkv", "main-query", "selected",
                                  "attention-result", "projection-input", "out_local", "out_reduced")),
    *(f"writer.exit.19.{site}" for site in ("block", "residual", "injection")),
""".rstrip())
                path = "target/qwen4-model.py"
                edit(path, '            if layer_idx < 19:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier',
                     '            if layer_idx < 20:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier')
            if len(sys.argv) in (12, 14, 16, 17, 19, 20, 21, 23):
                path = "target/qwen_gdn_linear_attn.py"
                anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(18, hidden_states, projected_states_qkvz)'
                edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    apply_dictionary_gdn5_qkvz, apply_dictionary_writer_gdn5,
                )

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn18")
                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=18)
                observe_target_layer("gdn18.qkvz_effective", projected_states_qkvz)
""" + anchor)
            if len(sys.argv) >= 16:
                path = "gate/radiance_grouped_observer.py"
                edit(path, '"attn_hc19.", "mlp_hc19."))):',
                     '"attn_hc19.", "mlp_hc19.", "layer20.", "gdn20.", "attn_hc20.", "mlp_hc20.", "mlp20."))):')
                edit(path, '_DICTIONARY_GDN18_STREAMED = {}',
                     '_DICTIONARY_GDN18_STREAMED = {}\n_DICTIONARY_GDN20_STREAMED = {}')
                edit(path, '"writer-gdn18", "writer-gdn17-out"):\n        shapes',
                     '"writer-gdn18", "writer-gdn17-out", "gdn20"):\n        shapes')
                anchor = '        registry, limit = _DICTIONARY_GDN18_STREAMED, 8'
                edit(path, anchor, anchor + '\n    if family == "gdn20":\n'
                     '        registry, limit = _DICTIONARY_GDN20_STREAMED, 4')
                edit(path, '"gdn17", "gdn18") else 56 * 1024',
                     '"gdn17", "gdn18", "gdn20") else 56 * 1024')
                path = "target/qwen_gdn_linear_attn.py"
                anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(20, hidden_states, projected_states_qkvz)'
                edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    capture_dictionary_mlp6, observe_target_layer,
                )

                observe_target_layer("gdn20.qkvz_input", hidden_states)
                observe_target_layer("gdn20.qkvz_raw", projected_states_qkvz)
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn20")
""" + anchor)
                path = "gate/radiance_grouped_observer.py"
                edit(path, '(18, "qkvz")):', '(18, "qkvz"), (19, "qkv")):')
                edit(path, 'width = {"qkvz": 6144, "out": 2048, "gate-up": 512, "q": 4096, "hc-down": 272}[kind]',
                     'width = {"qkvz": 6144, "qkv": 4608, "out": 2048, "gate-up": 512, "q": 4096, "hc-down": 272}[kind]')
                edit(path, '"writer-gdn17-out": (2048, "out")}[family]',
                     '"writer-gdn17-out": (2048, "out"), "writer-qsa19": (4608, "qkv")}[family]')
                edit(path, '    if (family == "writer-gdn17-out" and rank != 1)',
                     '    if (family in ("writer-gdn17-out", "writer-qsa19") and rank != 1)')
                path = "target/qsa.py"
                anchor = '            qkv = replay_qsa19_qkv_reference(hidden_states, qkv)'
                edit(path, anchor, """            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                apply_dictionary_gdn5_qkvz, apply_dictionary_writer_gdn5,
            )

            if self.qkv_proj.bias is None:
                qkv = apply_dictionary_writer_gdn5(hidden_states, qkv, family="writer-qsa19")
                qkv = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.qkv_proj.weight, qkv, layer=19, kind="qkv")
""" + anchor)
            if len(sys.argv) >= 17:
                path = "gate/radiance_grouped_observer.py"
                edit(path, '"writer-qsa19": (4608, "qkv")}[family]',
                     '"writer-qsa19": (4608, "qkv"), "writer-qsa19-out": (2048, "out")}[family]')
                lineage20 = lineage18[:-1] + ', ".layers.20.linear_attn")'
                lineage21 = lineage20[:-1] + ', ".layers.21.linear_attn")'
                edit(path, f"and layer.prefix.endswith({lineage18})):",
                     f"and layer.prefix.endswith({lineage21})):")
                edit(path, '"attn_hc20.", "mlp_hc20.", "mlp20."))):',
                     '"attn_hc20.", "mlp_hc20.", "mlp20.", "gdn21.", "layer21.", "mlp21."))):')
                edit(path, '"writer-qsa19", "writer-qsa19-out")\n    if writer:',
                     '"writer-qsa19", "writer-qsa19-out", "writer-gdn21")\n    if writer:')
                edit(path, '"writer-gdn17-out", "gdn20"):\n        shapes',
                     '"writer-gdn17-out", "gdn20", "gdn21", "writer-gdn21"):\n        shapes')
                edit(path, '_DICTIONARY_GDN20_STREAMED = {}',
                     '_DICTIONARY_GDN20_STREAMED = {}\n_DICTIONARY_GDN21_STREAMED = {}\n_DICTIONARY_GDN21_WRITERS = set()')
                anchor = '        registry, limit = _DICTIONARY_GDN20_STREAMED, 4'
                edit(path, anchor, anchor + '\n    if family == "gdn21":\n'
                     '        registry, limit = _DICTIONARY_GDN21_STREAMED, 4')
                anchor = '            writer_frames, writer_limit = _DICTIONARY_QSA19_WRITERS, 8'
                edit(path, anchor, anchor + '\n        if family == "writer-gdn21":\n'
                     '            writer_frames, writer_limit = _DICTIONARY_GDN21_WRITERS, 4')
                edit(path, '"gdn18", "gdn20") else 56 * 1024',
                     '"gdn18", "gdn20", "gdn21") else 56 * 1024')
                edit(path, '_WRITER_FRONTIER_SITES = {', '_WRITER_FRONTIER_SITES = {\n    "gdn21.qkvz_input", "gdn21.qkvz_raw",')
                edit(path, 'site.startswith("exit.")) or site.startswith(("successor.layer0.",',
                     'site.startswith("exit.")) or site in ("exit.19.residual", "exit.19.injection")'
                     ' or site.startswith(("successor.layer0.",')
                path = "target/qwen_gdn_linear_attn.py"
                source = (new / path).read_text()
                if source.count(lineage18) != 4:
                    raise ValueError("Block 20 state lineage anchors changed")
                edit(path, source, source.replace(lineage18, lineage21))
                anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(21, hidden_states, projected_states_qkvz)'
                edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    capture_dictionary_mlp6, observe_target_layer,
                )

                observe_target_layer("gdn21.qkvz_input", hidden_states)
                observe_target_layer("gdn21.qkvz_raw", projected_states_qkvz)
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn21")
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn21")
""" + anchor)
                path = "target/linear.py"
                anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-qsa19-out")'
                edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-qsa19-out")""")
            if len(sys.argv) >= 19:
                path = "gate/radiance_grouped_observer.py"
                edit(path, '(19, "qkv")):', '(19, "qkv"), (21, "qkvz")):')
                edit(path, '"writer-qsa19", "writer-qsa19-out", "writer-gdn21")\n    if writer:',
                     '"writer-qsa19", "writer-qsa19-out", "writer-gdn21", "writer-gdn20")\n    if writer:')
                edit(path, '"gdn21", "writer-gdn21"):\n        shapes',
                     '"gdn21", "writer-gdn21", "writer-gdn20"):\n        shapes')
                edit(path, '_DICTIONARY_GDN21_WRITERS = set()',
                     '_DICTIONARY_GDN21_WRITERS = set()\n_DICTIONARY_GDN20_WRITERS = set()')
                anchor = '            writer_frames, writer_limit = _DICTIONARY_GDN21_WRITERS, 4'
                edit(path, anchor, anchor + '\n        if family == "writer-gdn20":\n'
                     '            writer_frames, writer_limit = _DICTIONARY_GDN20_WRITERS, 4')
                path = "target/qwen_gdn_linear_attn.py"
                anchor = """                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn20")"""
                edit(path, anchor, anchor + """
                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn20")""")
                path = "gate/radiance_grouped_observer.py"
                edit(path, '_WRITER_FRONTIER_SITES = {', """_WRITER_FRONTIER_SITES = {
    *(f"writer.exit.{layer:02d}.{kind}" for layer in (20, 21)
      for kind in ("residual", "block", "injection")),
    *(f"gdn{layer}.{kind}" for layer in (20, 21)
      for kind in ("qkvz_input", "qkvz_raw", "conv", "recurrent", "normalized", "out_local", "out_reduced")),
    *(f"layer{layer}.{kind}" for layer in (20, 21)
      for kind in ("input", "attention_input", "attention_result", "mlp_input", "mlp_result",
                   "hc_residual_in", "hc_residual_out", "hc_block_in", "hc_injection_in")),
""".rstrip())
                path = "target/qwen4-model.py"
                edit(path, '            if layer_idx < 20:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier',
                     '            if layer_idx < 22:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier')
                path = "gate/radiance_grouped_observer.py"
                if len(sys.argv) >= 20:
                    edit(path, '"writer-gdn21", "writer-gdn20")\n    if writer:',
                         '"writer-gdn21", "writer-gdn20", "writer-gdn20-out")\n    if writer:')
                    edit(path, '"gdn21", "writer-gdn21", "writer-gdn20"):\n        shapes',
                         '"gdn21", "writer-gdn21", "writer-gdn20", "writer-gdn20-out"):\n        shapes')
                    edit(path, 'if family == "writer-gdn20":\n            writer_frames, writer_limit = _DICTIONARY_GDN20_WRITERS, 4',
                         'if family in ("writer-gdn20", "writer-gdn20-out"):\n'
                         '            writer_frames, writer_limit = _DICTIONARY_GDN20_WRITERS, 8')
                    edit(path, '_WRITER_FRONTIER_SITES = {', '_WRITER_FRONTIER_SITES = {\n    "gdn20.out_input",')
                    path = "target/linear.py"
                    anchor = '                capture_gdn_operands(20, input_parallel, self.weight, output_parallel, kind="out")'
                    edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("gdn20.out_input", input_parallel)
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn20-out")""")
                    path = "gate/radiance_grouped_observer.py"
                    edit(path, '"writer-qsa19-out": (2048, "out")}[family]',
                         '"writer-qsa19-out": (2048, "out"), "writer-gdn20": (6144, "qkvz")}[family]')
                    edit(path, 'family in ("writer-gdn17-out", "writer-qsa19") and rank != 1',
                         'family in ("writer-gdn17-out", "writer-qsa19", "writer-gdn20") and rank != 1')
                    path = "target/qwen_gdn_linear_attn.py"
                    anchor = """                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="writer-gdn20")"""
                    edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn20")""")
                else:
                    edit(path, '"writer-qsa19-out": (2048, "out")}[family]',
                         '"writer-qsa19-out": (2048, "out"), "writer-gdn21": (6144, "qkvz")}[family]')
                    edit(path, 'family in ("writer-gdn17-out", "writer-qsa19") and rank != 1',
                         'family in ("writer-gdn17-out", "writer-qsa19", "writer-gdn21") and rank != 1')
                    path = "target/qwen_gdn_linear_attn.py"
                    anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(21, hidden_states, projected_states_qkvz)'
                    edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    apply_dictionary_gdn5_qkvz, apply_dictionary_writer_gdn5,
                )

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn21")
                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=21)
                observe_target_layer("gdn21.qkvz_effective", projected_states_qkvz)
""" + anchor)
            if len(sys.argv) >= 21:
                path = "gate/radiance_grouped_observer.py"
                edit(path, '"writer-gdn20": (6144, "qkvz")}[family]',
                     '"writer-gdn20": (6144, "qkvz"), "writer-gdn20-out": (2048, "out")}[family]')
                path = "target/linear.py"
                anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="writer-gdn20-out")'
                edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-gdn20-out")""")
            if len(sys.argv) == 23:
                path = "gate/radiance_grouped_observer.py"
                edit(path, '"writer-gdn20-out": (2048, "out")}[family]',
                     '"writer-gdn20-out": (2048, "out"), "writer-gdn21": (6144, "qkvz")}[family]')
                path = "target/qwen_gdn_linear_attn.py"
                anchor = '                projected_states_qkvz = replay_gdn_qkvz_reference(21, hidden_states, projected_states_qkvz)'
                edit(path, anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    apply_dictionary_gdn5_qkvz, apply_dictionary_writer_gdn5,
                )

                projected_states_qkvz = apply_dictionary_writer_gdn5(
                    hidden_states, projected_states_qkvz, family="writer-gdn21")
                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=21)
                observe_target_layer("gdn21.qkvz_effective", projected_states_qkvz)
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-nine-writer-shared-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '_DICTIONARY_GDN9_WRITER_OUT = set()',
         '_DICTIONARY_GDN9_WRITER_OUT = set()\n_DICTIONARY_MLP9_WRITER = set()')
    edit(path, '"writer-gdn9", "writer-gdn9-out")\n    if writer:',
         '"writer-gdn9", "writer-gdn9-out", "writer-mlp9")\n    if writer:')
    edit(path, '        writer_limit = 4 if family == "writer-gdn9-out" else 20',
         '        if family == "writer-mlp9":\n            writer_frames = _DICTIONARY_MLP9_WRITER\n'
         '        writer_limit = 4 if family in ("writer-gdn9-out", "writer-mlp9") else 20')
    anchor = '    if family == "gdn9":\n        shapes = {"qkvz": (2048, 6144), "out": (2048, 2048)}'
    edit(path, anchor, anchor + '\n    if family == "writer-mlp9":\n        shapes = {"gate-up": (2048, 512)}')
    anchor = '                    observe_dictionary_writer_frontier(target, tensor)'
    edit("target/qwen4-model.py", '                def capture(_module, args, output):',
         '                def capture(module, args, output):')
    edit("target/qwen4-model.py", anchor, anchor + """
                    if site == "gate-up":
                        from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                        capture_dictionary_mlp6("gate-up", args[0], module.weight, tensor, family="writer-mlp9")""")
elif sys.argv[3:] == ["--dictionary-block-nine-writer-mlp-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '_WRITER_FRONTIER_SITES = {'
    edit(path, anchor, anchor + """
    *(f"mlp_hc9.{kind}" for kind in ("residual_in", "block_in", "injection_in", "residual_out",
                                     "norm", "down_packed", "silu", "up")),
    *(f"mlp9.{kind}" for kind in ("router", "shared", "experts")),
    *(f"mlp9.{kind}.{side}" for kind in ("gate-up", "down", "gate") for side in ("input", "output")),
""")
    edit("target/hyperconnection.py", 'for layer in (2, 3, 4, 5, 6, 8) for branch in ("attn", "mlp")\n             if layer != 8 or branch == "mlp"',
         'for layer in (2, 3, 4, 5, 6, 8, 9) for branch in ("attn", "mlp")\n             if layer not in (8, 9) or branch == "mlp"')
    anchor = '        if prefix.endswith(".layers.6.mlp"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6, observe_target_layer'
    edit("target/qwen4-model.py", anchor, """        if prefix.endswith(".layers.9.mlp"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier

            def writer_mlp_tap(site, *, operands=False):
                def capture(_module, args, output):
                    tensor = output[0] if isinstance(output, tuple) else output
                    if operands:
                        observe_dictionary_writer_frontier(f"mlp9.{site}.input", args[0])
                    target = f"mlp9.{site}.output" if operands else f"mlp9.{site}"
                    observe_dictionary_writer_frontier(target, tensor)
                return capture

            self.gate.register_forward_hook(writer_mlp_tap("router"))
            self.experts.register_forward_hook(writer_mlp_tap("experts"))
            if self.shared_expert is not None:
                self.shared_expert.register_forward_hook(writer_mlp_tap("shared"))
                self.shared_expert.gate_up_proj.register_forward_hook(writer_mlp_tap("gate-up", operands=True))
                self.shared_expert.down_proj.register_forward_hook(writer_mlp_tap("down", operands=True))
                self.shared_expert.expert_gate.register_forward_hook(writer_mlp_tap("gate", operands=True))
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] in (
        "--dictionary-gdn9-writer-output-apply", "--dictionary-block-nine-writer-shared-apply"):
    shared = sys.argv[3] == "--dictionary-block-nine-writer-shared-apply"
    family, width = ("writer-mlp9", 512) if shared else ("writer-gdn9-out", 2048)
    plan = Path(sys.argv[4])
    prefix = f"{family}-rank0"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    fields = json.loads(manifest)
    if (len(manifest) > 4096 or len(raw) != width * 2
            or (fields["rank"], fields["family"], fields["width"], fields["positions"])
            != (0, family, width, [45])
            or hashlib.sha256(raw).hexdigest() != fields["canonical_sha256"]):
        raise ValueError("Block 9 writer projection did not match the certified rank-zero position")
    names = []
    for suffix, payload in (("manifest", manifest), ("raw", raw),
                            ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with destination.open("xb") as stream:
            stream.write(payload)
        destination.chmod(0o600)
        os.chown(destination, *owner)
        records.append(destination)
        names.append(destination.name)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    if shared:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(family == "writer-gdn9-out" and rank != 0):',
             '(family in ("writer-gdn9-out", "writer-mlp9") and rank != 0):')
        edit(path, '"writer-gdn9-out": (2048, "out")}[family]',
             '"writer-gdn9-out": (2048, "out"), "writer-mlp9": (512, "gate-up")}[family]')
        edit(path, '_WRITER_FRONTIER_SITES = {',
             '_WRITER_FRONTIER_SITES = {\n    "mlp9.gate-up.effective",')
        anchor = '                        capture_dictionary_mlp6("gate-up", args[0], module.weight, tensor, family="writer-mlp9")'
        edit("target/qwen4-model.py", anchor, anchor + """
                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                        effective = apply_dictionary_writer_gdn5(args[0], tensor, family="writer-mlp9")
                        observe_dictionary_writer_frontier("mlp9.gate-up.effective", effective)
                        if effective is not tensor:
                            return (effective, *output[1:]) if isinstance(output, tuple) else effective""")
    else:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(family == "writer-gdn6" and rank != 1):',
             '(family == "writer-gdn6" and rank != 1) or (family == "writer-gdn9-out" and rank != 0):')
        edit(path, '"writer-gdn9": (6144, "qkvz")}[family]',
             '"writer-gdn9": (6144, "qkvz"), "writer-gdn9-out": (2048, "out")}[family]')
        edit(path, '"gdn9.projection_input", "successor.layer10.qkvz_input"',
             '"gdn9.projection_input", "gdn9.writer_out_effective", "successor.layer10.qkvz_input"')
        anchor = '                                        family="writer-gdn9-out")'
        edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

                output_parallel = apply_dictionary_writer_gdn5(
                    input_parallel, output_parallel, family="writer-gdn9-out")
                observe_target_layer("gdn9.writer_out_effective", output_parallel)""")
elif sys.argv[3:] == ["--dictionary-gdn9-writer-output-operands"]:
    path = "gate/radiance_grouped_observer.py"
    signature = "def capture_dictionary_mlp6(kind, inputs, weight, output, *, family='mlp6'):"
    edit(path, signature, "_DICTIONARY_GDN9_WRITER_OUT = set()\n\n\n" + signature)
    source = (new / path).read_text()
    start = source.index(signature)
    end = source.index("\n\ndef ", start + len(signature))
    capture = source[start:end]
    updated = capture.replace('"writer-gdn8", "writer-gdn9")\n    if writer:',
                              '"writer-gdn8", "writer-gdn9", "writer-gdn9-out")\n    if writer:')
    updated = updated.replace('    if writer:\n        key = family, step', """    if writer:
        writer_frames = _DICTIONARY_GDN9_WRITER_OUT if family == "writer-gdn9-out" else _WRITER_PROJECTION_FRAMES
        writer_limit = 4 if family == "writer-gdn9-out" else 20
        key = family, step""").replace(
        'key in _WRITER_PROJECTION_FRAMES or len(_WRITER_PROJECTION_FRAMES) >= 20',
        'key in writer_frames or len(writer_frames) >= writer_limit').replace(
        'for entry in _WRITER_PROJECTION_FRAMES', 'for entry in writer_frames').replace(
        '_WRITER_PROJECTION_FRAMES.add((family, step))', 'writer_frames.add((family, step))')
    if any(marker not in updated for marker in (
            '"writer-gdn9-out")\n    if writer:', 'key in writer_frames', 'writer_frames.add')):
        raise ValueError("missing writer output capture anchors")
    edit(path, capture, updated)
    anchor = '                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn9")'
    edit("target/linear.py", anchor, anchor + """
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel,
                                        family="writer-gdn9-out")""")
elif sys.argv[3:] == ["--dictionary-block-ten-writer-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '_WRITER_FRONTIER_SITES = {'
    edit(path, anchor, anchor + """
    *(f"writer.exit.{layer:02d}.{kind}" for layer in (9, 10, 11, 12)
      for kind in ("residual", "block", "injection")),
    *(f"layer{layer}.{kind}" for layer in (10, 11, 12)
      for kind in ("input", "attention_input", "attention_result", "mlp_input", "mlp_result")),
    *(f"gdn{layer}.{kind}" for layer in (8, 9, 10, 12)
      for kind in ("qkv", "a", "b", "conv", "recurrent", "z", "normalized", "out_local", "out_reduced")),
    "gdn9.projection_input", "successor.layer10.qkvz_input", "successor.layer10.qkvz_raw",
""")
    edit("target/qwen4-model.py", '            if layer_idx < 9:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier',
         '            if layer_idx < 13:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier')
elif sys.argv[3:] == ["--dictionary-block-nine-projection-operands"]:
    path = "gate/radiance_grouped_observer.py"
    signature = "def capture_dictionary_mlp6(kind, inputs, weight, output, *, family='mlp6'):"
    edit(path, signature, "_DICTIONARY_GDN9_STREAMED = {}\n\n\n" + signature)
    anchor = '    if family == "hc8":\n        shapes = {"down": (8192, 272)}'
    edit(path, anchor, anchor + '\n    if family == "gdn9":\n        shapes = {"qkvz": (2048, 6144), "out": (2048, 2048)}')
    anchor = '    if family == "hc8":\n        registry, limit = _DICTIONARY_HC8_STREAMED, 4'
    edit(path, anchor, anchor + '\n    if family == "gdn9":\n        registry, limit = _DICTIONARY_GDN9_STREAMED, 8')
    edit(path, 'max_frame_bytes = 64 * 1024 if family == "block8" else 56 * 1024',
         'max_frame_bytes = 64 * 1024 if family in ("block8", "gdn9") else 56 * 1024')
    anchor = '                observe_target_layer("gdn9.qkvz_raw", projected_states_qkvz)'
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                capture_dictionary_mlp6("qkvz", hidden_states, self.in_proj_qkvz.weight,
                                        projected_states_qkvz, family="gdn9")""")
    anchor = '                capture_gdn_operands(9, input_parallel, self.weight, output_parallel, kind="out")'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                observe_target_layer("gdn9.projection_input", input_parallel)
                capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="gdn9")""")
elif len(sys.argv) == 5 and sys.argv[3] in (
        "--dictionary-block-eight-hc-apply", "--dictionary-block-nine-qkvz-apply",
        "--dictionary-block-twelve-hc-apply"):
    layer, kind, columns = {
        "--dictionary-block-eight-hc-apply": (8, "hc-down", 272),
        "--dictionary-block-nine-qkvz-apply": (9, "qkvz", 6144),
        "--dictionary-block-twelve-hc-apply": (12, "hc-down", 272),
    }[sys.argv[3]]
    plan = Path(sys.argv[4])
    names = []
    for rank in (0, 1):
        prefix = f"block{layer}-{kind}-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        if (len(manifest) > 4096 or len(raw) != 4 * columns * 2
                or hashlib.sha256(raw).hexdigest() != json.loads(manifest)["canonical_sha256"]):
            raise ValueError("Canonical projection reference failed payload checks")
        for suffix, payload in (("manifest", manifest), ("raw", raw),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with destination.open("xb") as stream:
                stream.write(payload)
            destination.chmod(0o600)
            os.chown(destination, *owner)
            records.append(destination)
            names.append(destination.name)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    if layer == 9:
        edit("gate/radiance_grouped_observer.py", '(8, "hc-down")):', '(8, "hc-down"), (9, "qkvz")):')
        anchor = '                observe_target_layer("gdn9.qkvz_effective", projected_states_qkvz)'
        edit("target/qwen_gdn_linear_attn.py", anchor, """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                projected_states_qkvz = apply_dictionary_gdn5_qkvz(
                    hidden_states, self.in_proj_qkvz.weight, projected_states_qkvz, layer=9)
""" + anchor)
    elif layer == 12:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(12, "out")):', '(12, "out"), (12, "hc-down")):')
        edit(path, '    if kind == "hc-down" and (digest(result[start:start + 3])',
             '    if layer == 8 and kind == "hc-down" and (digest(result[start:start + 3])')
        anchor = '    if kind == "gate-up" and digest(result[start:start + 3])'
        edit(path, anchor, """    if layer == 12 and kind == "hc-down" and (
            digest(result[start:start + 2]) != digest(stock[start:start + 2])
            or digest(result[start + 3:stop]) != digest(stock[start + 3:stop])
            or digest(result[start:stop, 256:]) != digest(stock[start:stop, 256:])):
        raise ValueError("Block 12 HC correction changed another position or the packed injection/padding")
""" + anchor)
        anchor = '                        down_and_injection, family="hc12")'
        edit("target/hyperconnection.py", anchor, anchor + """
                    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                    down_and_injection = apply_dictionary_gdn5_qkvz(
                        xn, self.input_mix_weight_down_block_inject.weight, down_and_injection,
                        layer=12, kind="hc-down")
                    observe_target_layer("mlp_hc12.down_effective", down_and_injection)""")
    else:
        path = "gate/radiance_grouped_observer.py"
        edit(path, '(7, "q"), (7, "out")):', '(7, "q"), (7, "out"), (8, "hc-down")):')
        edit(path, '"q": 4096}[kind]', '"q": 4096, "hc-down": 272}[kind]')
        anchor = '    prefix = root / f"block{layer}-{kind}-rank{rank}"'
        edit(path, anchor, '    input_width = 8192 if kind == "hc-down" else 2048\n' + anchor)
        edit(path, 'or inputs.shape != (rows, 2048) or weight.shape != (width, 2048) or stock.shape != (rows, width)',
             'or inputs.shape != (rows, input_width) or weight.shape != (width, input_width) or stock.shape != (rows, width)')
        anchor = '    if kind == "gate-up" and digest(result[start:start + 3])'
        edit(path, anchor, """    if kind == "hc-down" and (digest(result[start:start + 3]) != digest(stock[start:start + 3])
            or digest(result[start:stop, 256:]) != digest(stock[start:stop, 256:])):
        raise ValueError("Block 8 HC correction changed another position or the packed injection/padding")
""" + anchor)
        anchor = '                        down_and_injection, family="hc8")'
        edit("target/hyperconnection.py", anchor, anchor + """
                    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

                    down_and_injection = apply_dictionary_gdn5_qkvz(
                        xn, self.input_mix_weight_down_block_inject.weight, down_and_injection,
                        layer=8, kind="hc-down")
                    observe_target_layer("mlp_hc8.down_effective", down_and_injection)""")
elif sys.argv[3:] == ["--dictionary-block-eight-hc-operands"]:
    path = "gate/radiance_grouped_observer.py"
    signature = "def capture_dictionary_mlp6(kind, inputs, weight, output, *, family='mlp6'):"
    edit(path, signature, "_DICTIONARY_HC8_STREAMED = {}\n\n\n" + signature)
    source = (new / path).read_text()
    start = source.index(signature)
    end = source.index("\n\ndef ", start + len(signature))
    capture = source[start:end]
    updated = capture.replace('    width, columns = shapes[kind]', """    if family == "hc8":
        shapes = {"down": (8192, 272)}
    width, columns = shapes[kind]""").replace(
        '    count = 2 if writer else 4', """    if family == "hc8":
        registry, limit = _DICTIONARY_HC8_STREAMED, 4
    count = 2 if writer else 4""").replace(
        '    if writer:\n        key = family, step', """    if family == "hc8":
        max_frame_bytes = 4 * (8192 + 272) * 2
    if writer:
        key = family, step""")
    if any(marker not in updated for marker in (
            'shapes = {"down": (8192, 272)}', 'registry, limit = _DICTIONARY_HC8_STREAMED, 4',
            'max_frame_bytes = 4 * (8192 + 272) * 2')):
        raise ValueError("missing bounded HC8 streaming capture anchors")
    edit(path, capture, updated)
    anchor = '                observe_target_layer(block2_site + "down_packed", down_and_injection)'
    edit("target/hyperconnection.py", anchor, anchor + """
                if block2_site == "mlp_hc8.":
                    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

                    capture_dictionary_mlp6(
                        "down", xn, self.input_mix_weight_down_block_inject.weight,
                        down_and_injection, family="hc8")""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-corrected-qsa7-output-block8-trace":
    plan = Path(sys.argv[4])
    names = []
    for rank in (0, 1):
        prefix = f"block7-out-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 2048 * 2:
            raise ValueError("QSA7 output reference exceeds its certified descriptor")
        for suffix, payload in (("manifest", manifest), ("raw", raw),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with destination.open("xb") as stream:
                stream.write(payload)
            destination.chmod(0o600)
            os.chown(destination, *owner)
            records.append(destination)
            names.append(destination.name)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(6, "gate-up"), (7, "q")):', '(6, "gate-up"), (7, "q"), (7, "out")):')
    edit(path, '"layer8.", "gdn8.", "layer9."', '"layer8.", "gdn8.", "mlp_hc8.", "layer9."')
    anchor = '            capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa7")'
    edit("target/linear.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

            output_parallel = apply_dictionary_gdn5_qkvz(
                input_parallel, self.weight, output_parallel, layer=7, kind="out")
            observe_target_layer("qsa7.out_effective", output_parallel)""")
    path = "target/hyperconnection.py"
    edit(path, 'for layer in (2, 3, 4, 5, 6) for branch in ("attn", "mlp")',
         'for layer in (2, 3, 4, 5, 6, 8) for branch in ("attn", "mlp")\n             if layer != 8 or branch == "mlp"')
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-corrected-qsa7-consumer-projection":
    plan = Path(sys.argv[4])
    names = []
    for rank in (0, 1):
        prefix = f"block7-q-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 4096 * 2:
            raise ValueError("QSA7 consumer projection payload exceeds its certified descriptor")
        for suffix, payload in (("manifest", manifest), ("raw", raw),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
            with destination.open("xb") as stream:
                stream.write(payload)
            destination.chmod(0o600)
            os.chown(destination, *owner)
            records.append(destination)
            names.append(destination.name)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '(6, "out"), (6, "gate-up")):', '(6, "out"), (6, "gate-up"), (7, "q")):')
    edit(path, 'width = {"qkvz": 6144, "out": 2048, "gate-up": 512}[kind]',
         'width = {"qkvz": 6144, "out": 2048, "gate-up": 512, "q": 4096}[kind]')
    anchor = '            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="qsa7")'
    edit("target/qsa.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

            query_rows = apply_dictionary_gdn5_qkvz(
                hidden_states, self.qkv_proj.weight[:4096], qkv[:, :4096], layer=7, kind="q")
            qkv = torch.cat((query_rows, qkv[:, 4096:]), dim=-1)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-corrected-gdn6-mlp-apply":
    plan = Path(sys.argv[4])
    prefix = "block6-gate-up-rank1"
    manifest = (plan / "mlp6-gate-up-rank1.manifest").read_bytes()
    payload = (plan / "mlp6-gate-up-rank1.raw").read_bytes()
    if len(manifest) > 4096 or len(payload) != 4 * 512 * 2:
        raise ValueError("GDN6 MLP certificate exceeds its descriptor")
    for suffix, value in (("manifest", manifest), ("raw", payload),
                          ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        (new / "observer/panel-1" / f"{prefix}.{suffix}").write_bytes(value)
    edit("gate/radiance_grouped_observer.py",
         'and (layer, kind) not in ((5, "qkvz"), (6, "qkvz"), (6, "out")):',
         'and (layer, kind) not in ((5, "qkvz"), (6, "qkvz"), (6, "out"), (6, "gate-up")):')
elif len(sys.argv) == 6 and sys.argv[3] == "--dictionary-corrected-gdn6-output-and-state-writers":
    writer_plan, output_plan = map(Path, sys.argv[4:])
    names = []
    for layer in (8, 9):
        for rank in (0, 1):
            prefix = f"writer-gdn{layer}-rank{rank}"
            manifest = (writer_plan / f"{prefix}.manifest").read_bytes()
            raw = (writer_plan / f"{prefix}.raw").read_bytes()
            fields = json.loads(manifest)
            if (len(manifest) > 4096 or fields["rank"] != rank or fields["family"] != f"writer-gdn{layer}"
                    or fields["positions"] not in ([44], [45], [44, 45])
                    or len(raw) != len(fields["positions"]) * 12288):
                raise ValueError("state writer batch exceeds the certified descriptor")
            for suffix, payload in (("manifest", manifest), ("raw", raw),
                                    ("seal", hashlib.sha256(manifest).hexdigest().encode())):
                destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
                with destination.open("xb") as stream:
                    stream.write(payload)
                destination.chmod(0o600)
                os.chown(destination, *owner)
                records.append(destination)
                names.append(destination.name)
    for rank in (0, 1):
        prefix = f"block6-out-rank{rank}"
        manifest = (output_plan / f"{prefix}.manifest").read_bytes()
        raw = (output_plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 2048 * 2:
            raise ValueError("GDN6 output reference exceeds the certified descriptor")
        for suffix, payload in (("manifest", manifest), ("raw", raw),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            (new / "observer/panel-1" / f"{prefix}.{suffix}").write_bytes(payload)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and (layer, kind) not in ((5, "qkvz"), (6, "qkvz")):',
         'and (layer, kind) not in ((5, "qkvz"), (6, "qkvz"), (6, "out")):')
    edit(path, '"writer-gdn6": (6144, "qkvz")}[family]',
         '"writer-gdn6": (6144, "qkvz"), "writer-gdn8": (6144, "qkvz"), "writer-gdn9": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 20),
                                   ("qkvz_in", "mixed_qkvz", " " * 16)):
        anchor = f'{indent}{output} = apply_dictionary_writer_gdn5({inputs}, {output}, family="writer-gdn6")'
        edit(path, f'{indent[:-4]}if trace_layer == 6:\n{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5\n\n' + anchor,
             f'{indent[:-4]}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5\n\n'
             f'{indent[:-4]}{output} = apply_dictionary_writer_gdn5({inputs}, {output}, family=f"writer-gdn{{trace_layer}}")')
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-corrected-state-writer-gdn6-apply":
    prefix = "writer-gdn6-rank1"
    plan = Path(sys.argv[4])
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    fields = json.loads(manifest)
    if len(manifest) > 4096 or len(raw) != 12288 or fields["positions"] != [44] or fields["rank"] != 1:
        raise ValueError("GDN6 writer reference left its certified row")
    names = []
    for suffix, payload in (("manifest", manifest), ("raw", raw),
                            ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with destination.open("xb") as stream:
            stream.write(payload)
        destination.chmod(0o600)
        os.chown(destination, *owner)
        records.append(destination)
        names.append(destination.name)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    path = "gate/radiance_grouped_observer.py"
    edit(path, '    if family == "writer-qsa7" and rank != 0:',
         '    if (family == "writer-qsa7" and rank != 0) or (family == "writer-gdn6" and rank != 1):')
    edit(path, '{"writer-gdn5": (6144, "qkvz"), "writer-qsa7": (4608, "qkv")}[family]',
         '{"writer-gdn5": (6144, "qkvz"), "writer-qsa7": (4608, "qkv"), "writer-gdn6": (6144, "qkvz")}[family]')
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 16),
                                   ("qkvz_in", "mixed_qkvz", " " * 12)):
        anchor = f'{indent}capture_dictionary_mlp6("qkvz", {inputs}, self.in_proj_qkvz.weight, {output}, family=f"writer-gdn{{trace_layer}}")'
        edit(path, anchor, anchor + f"""
{indent}if trace_layer == 6:
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

{indent}    {output} = apply_dictionary_writer_gdn5({inputs}, {output}, family="writer-gdn6")""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-corrected-writer-gdn6-consumer-apply":
    plan = Path(sys.argv[4])
    for rank in (0, 1):
        prefix = f"block6-qkvz-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 6144 * 2:
            raise ValueError("corrected writer consumer payload exceeds the GDN6 descriptor")
        for suffix, payload in (("manifest", manifest), ("raw", raw),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            (new / "observer/panel-1" / f"{prefix}.{suffix}").write_bytes(payload)
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'and (layer, kind) != (5, "qkvz"):',
         'and (layer, kind) not in ((5, "qkvz"), (6, "qkvz")):')
    edit(path, '    writer = family in ("writer-gdn5", "writer-qsa7")',
         '    writer = family in ("writer-gdn5", "writer-qsa7", "writer-gdn6", "writer-gdn8", "writer-gdn9")')
    edit(path, '    if family in ("block8", "writer-gdn5"):',
         '    if family in ("block8", "writer-gdn5", "writer-gdn6", "writer-gdn8", "writer-gdn9"):')
    edit(path, 'if (key in _WRITER_PROJECTION_FRAMES or len(_WRITER_PROJECTION_FRAMES) >= 8',
         'if (key in _WRITER_PROJECTION_FRAMES or len(_WRITER_PROJECTION_FRAMES) >= 20'
         '\n                or sum(entry[0] == family for entry in _WRITER_PROJECTION_FRAMES) >= 4')
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 12),
                                   ("qkvz_in", "mixed_qkvz", " " * 8)):
        anchor = f'{indent}if self.prefix.endswith(".layers.5.linear_attn"):\n{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6'
        edit(path, anchor, f"""{indent}if self.prefix.endswith((".layers.6.linear_attn", ".layers.8.linear_attn", ".layers.9.linear_attn")):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

{indent}    trace_layer = int(self.prefix.split(".")[-2])
{indent}    capture_dictionary_mlp6("qkvz", {inputs}, self.in_proj_qkvz.weight, {output}, family=f"writer-gdn{{trace_layer}}")
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-corrected-writer-qsa7-apply":
    plan = Path(sys.argv[4])
    prefix = "writer-qsa7-rank0"
    manifest = (plan / f"{prefix}.manifest").read_bytes()
    raw = (plan / f"{prefix}.raw").read_bytes()
    fields = json.loads(manifest)
    if len(manifest) > 4096 or len(raw) != 9216 or fields["positions"] != [44] or fields["rank"] != 0:
        raise ValueError("QSA7 writer reference is outside the certified focal row")
    names = []
    for suffix, payload in (("manifest", manifest), ("raw", raw),
                            ("seal", hashlib.sha256(manifest).hexdigest().encode())):
        destination = new / "observer/panel-1" / f"{prefix}.{suffix}"
        with destination.open("xb") as stream:
            stream.write(payload)
        destination.chmod(0o600)
        os.chown(destination, *owner)
        records.append(destination)
        names.append(destination.name)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         '"writer-gdn5-rank0.manifest", ' + ", ".join(map(json.dumps, names)) + ",")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def apply_dictionary_writer_gdn5(")
    end = source.index("\n\ndef ", start + 1)
    block = source[start:end]
    amended = block.replace('def apply_dictionary_writer_gdn5(inputs, stock):',
                            'def apply_dictionary_writer_gdn5(inputs, stock, *, family="writer-gdn5"):')
    amended = amended.replace('    prefix = root / f"writer-gdn5-rank{rank}"', '''    if family == "writer-qsa7" and rank != 0:
        return stock
    width, kind = {"writer-gdn5": (6144, "qkvz"), "writer-qsa7": (4608, "qkv")}[family]
    prefix = root / f"{family}-rank{rank}"''')
    amended = amended.replace('cell["family"] != "writer-gdn5" or cell["width"] != 6144',
                              'cell["family"] != family or cell["width"] != width')
    amended = amended.replace('len(positions) * 12288', 'len(positions) * width * 2').replace('stock.shape != (rows, 6144)', 'stock.shape != (rows, width)')
    amended = amended.replace('f"heldout-writer-gdn5-qkvz-', 'f"heldout-{family}-{kind}-')
    amended = amended.replace('sum(entry[0] == rank for entry in _WRITER_GDN5_APPLIED_ARMS)',
                              'sum(entry[:2] == (family, rank) for entry in _WRITER_GDN5_APPLIED_ARMS)')
    amended = amended.replace('    operand_changes = [key for key in arm if key != "step" and arm[key] != expected[key]]',
                              '''    if family == "writer-qsa7":
        comparable = ("slot", "rows")
        operand_changes = [key for key in comparable if arm[key] != expected[key]]
        operand_changes.extend(key for key in ("input_sha256", "stock_sha256")
                               if arm[key][0] != expected[key][0])
    else:
        operand_changes = [key for key in arm if key != "step" and arm[key] != expected[key]]''')
    amended = amended.replace('f"writer-gdn5-reject-', 'f"{family}-reject-').replace('f"writer-gdn5-apply-', 'f"{family}-apply-')
    amended = amended.replace('.reshape(-1, 6144)', '.reshape(-1, width)').replace('.add((rank, matched[0]))', '.add((family, rank, matched[0]))')
    if amended == block or 'operand_changes.extend' not in amended:
        raise ValueError("missing ordered writer projection anchors")
    edit(path, block, amended)
    anchor = '            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa7")'
    edit("target/qsa.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

            qkv = apply_dictionary_writer_gdn5(hidden_states, qkv, family="writer-qsa7")""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-corrected-writer-gdn5-consumer-apply":
    plan = Path(sys.argv[4])
    for rank in (0, 1):
        prefix = f"block5-qkvz-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 6144 * 2:
            raise ValueError("corrected writer consumer payload exceeds the GDN5 descriptor")
        for suffix, payload in (("manifest", manifest), ("raw", raw),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            (new / "observer/panel-1" / f"{prefix}.{suffix}").write_bytes(payload)
    anchor = """    if observes_new_writer_consumers(_observer_directory()):
        return stock
    packet, directory = _ACTIVE_PACKET, _observer_directory()"""
    edit("gate/radiance_grouped_observer.py", anchor, """    if observes_new_writer_consumers(_observer_directory()) and (layer, kind) != (5, "qkvz"):
        return stock
    packet, directory = _ACTIVE_PACKET, _observer_directory()""")
elif sys.argv[3:] == ["--dictionary-writer-gdn5-ordered-packet"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = """    matched = []
    for observed, expected in zip(cell["writer_packets"], cell["arms"], strict=True):
        if identity == observed and all(arm[key] == expected[key] for key in arm if key != "step"):
            matched.append(expected["step"])
    if (len(matched) != 1 or (rank, matched[0]) in _WRITER_GDN5_APPLIED_ARMS
            or json.loads(frame.read_bytes())["weight_sha256"] != cell["weight_sha256"]):
        raise ValueError("writer GDN5 left its certified operands")"""
    edit(path, anchor, """    completed = sum(entry[0] == rank for entry in _WRITER_GDN5_APPLIED_ARMS)
    if completed >= len(cell["arms"]):
        raise ValueError("writer GDN5 exceeded its four sealed placements")
    expected = cell["arms"][completed]
    writer_packet = cell["writer_packets"][completed]
    packet_changes = [key for key in identity if identity[key] != writer_packet[key]]
    operand_changes = [key for key in arm if key != "step" and arm[key] != expected[key]]
    if json.loads(frame.read_bytes())["weight_sha256"] != cell["weight_sha256"]:
        operand_changes.append("weight_sha256")
    if packet_changes or operand_changes:
        with (root / f"writer-gdn5-reject-rank-{rank}-step-{step:03}.json").open("x") as stream:
            json.dump(dict(rank=rank, step=step, expected_step=expected["step"],
                           packet_fields=packet_changes, operand_fields=operand_changes), stream)
        raise ValueError("writer GDN5 left its next sealed packet or operands")
    matched = [expected["step"]]""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-writer-gdn5-packet-bound":
    plan = Path(sys.argv[4])
    for rank in (0, 1):
        prefix = f"writer-gdn5-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        if len(manifest) > 4096 or "writer_packets" not in json.loads(manifest):
            raise ValueError("writer identity manifest exceeds its bound")
        (new / "observer/panel-1" / f"{prefix}.manifest").write_bytes(manifest)
        (new / "observer/panel-1" / f"{prefix}.seal").write_text(hashlib.sha256(manifest).hexdigest())
    path = "gate/radiance_grouped_observer.py"
    anchor = "def apply_dictionary_writer_gdn5(inputs, stock):"
    edit(path, anchor, "_WRITER_GDN5_APPLIED_ARMS = set()\n\n\n" + anchor)
    anchor = '    if arm not in cell["arms"] or json.loads(frame.read_bytes())["weight_sha256"] != cell["weight_sha256"]:'
    edit(path, anchor, """    ids, positions_in_packet = _PACKET_ARENA[step, :2, :rows].tolist()
    starts = packet["query_starts"]
    hmac_key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    identity = dict(
        graph_mode=packet["graph_mode"], query_starts=starts, positions=positions_in_packet,
        input_hmac=[_token_hmac(hmac_key, ids[a:b]) for a, b in zip(starts, starts[1:])],
        proposal_hmac=packet["proposal_hmac"], seed_hmac=[_token_hmac(hmac_key, ids[a:a + 1]) for a in starts[:-1]],
    )
    matched = []
    for observed, expected in zip(cell["writer_packets"], cell["arms"], strict=True):
        if identity == observed and all(arm[key] == expected[key] for key in arm if key != "step"):
            matched.append(expected["step"])
    if (len(matched) != 1 or (rank, matched[0]) in _WRITER_GDN5_APPLIED_ARMS
            or json.loads(frame.read_bytes())["weight_sha256"] != cell["weight_sha256"]):""")
    anchor = '    with (root / f"writer-gdn5-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:'
    edit(path, anchor, """    _WRITER_GDN5_APPLIED_ARMS.add((rank, matched[0]))
""" + anchor)
    anchor = '        json.dump(dict(rank=rank, step=step, slot=slot, positions=positions,'
    edit(path, anchor, '        json.dump(dict(rank=rank, step=step, reference_step=matched[0], slot=slot, positions=positions,')
elif sys.argv[3:] == ["--dictionary-writer-gdn5-native-control"]:
    marker = "writer-gdn5-native-control"
    destination = new / "observer/panel-1" / marker
    with destination.open("x") as stream:
        stream.write("Matched native writer and native consumer control.\n")
    destination.chmod(0o600)
    os.chown(destination, *owner)
    records.append(destination)
    edit("gate/run_resident_panels.py", '"writer-gdn5-observe-consumers",',
         f'"{marker}", "writer-gdn5-observe-consumers",')
    anchor = "def apply_dictionary_writer_gdn5(inputs, stock):"
    edit("gate/radiance_grouped_observer.py", anchor, anchor + f"""
    directory = _observer_directory()
    if directory and (Path(directory) / "{marker}").is_file():
        return stock""")
elif sys.argv[3:] == ["--dictionary-writer-gdn5-observe-consumers"]:
    marker = "writer-gdn5-observe-consumers"
    destination = new / "observer/panel-1" / marker
    with destination.open("x") as stream:
        stream.write("GDN5 writer application only; native consumer execution.\n")
    destination.chmod(0o600)
    os.chown(destination, *owner)
    records.append(destination)
    edit("gate/run_resident_panels.py", '"writer-gdn5-rank0.manifest",',
         f'"{marker}", "writer-gdn5-rank0.manifest",')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def apply_dictionary_gdn5_qkvz(inputs, weight, stock, *, layer=5, kind='qkvz'):"
    edit(path, anchor, f"""def observes_new_writer_consumers(directory):
    return bool(directory and (Path(directory) / "{marker}").is_file())


""" + anchor + """
    if observes_new_writer_consumers(_observer_directory()):
        return stock""")
    anchor = "def replay_dictionary_qsa7_factorial(native, query, keys, values, logical, table, owners, stock):"
    edit(path, anchor, anchor + """
    if observes_new_writer_consumers(_observer_directory()):
        return""")
    anchor = '    layer_id = 8 if layer.prefix.endswith(".layers.8.linear_attn") else 6'
    edit(path, anchor, """    if observes_new_writer_consumers(directory):
        return native(inputs, state, weight, bias, activation, **kwargs)
""" + anchor)
    anchor = '        return observe_dictionary_gdn4_writer(native, layer=6, **kwargs)\n    slot = _heldout_event_slot(root, packet)'
    edit(path, anchor, """        return observe_dictionary_gdn4_writer(native, layer=6, **kwargs)
    if observes_new_writer_consumers(directory):
        return native(**kwargs)
    slot = _heldout_event_slot(root, packet)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-writer-gdn5-apply":
    plan = Path(sys.argv[4])
    payloads = {}
    for rank in (0, 1):
        prefix = f"writer-gdn5-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) not in (12288, 24576):
            raise ValueError("writer GDN5 payload exceeds its bounded descriptor")
        payloads.update({f"{prefix}.manifest": manifest, f"{prefix}.raw": raw,
                         f"{prefix}.seal": hashlib.sha256(manifest).hexdigest().encode()})
    for name, payload in payloads.items():
        destination = new / "observer/panel-1" / name
        with destination.open("xb") as stream:
            stream.write(payload)
        destination.chmod(0o600)
        os.chown(destination, *owner)
        records.append(destination)
    edit("gate/run_resident_panels.py", '"block6-gate-up-rank1.seal",',
         '"block6-gate-up-rank1.seal", ' + ", ".join(map(json.dumps, payloads)) + ",")
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_gdn_producer(kind, inputs, weight, output, *, layer):"
    edit(path, anchor, """def apply_dictionary_writer_gdn5(inputs, stock):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if not directory or packet is None or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE:
        return stock
    import torch
    from successor_gdn_staged_holdout import digest

    root = Path(directory)
    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = focal["slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    prefix = root / f"writer-gdn5-rank{rank}"
    manifest = prefix.with_suffix(".manifest").read_bytes()
    raw = prefix.with_suffix(".raw").read_bytes()
    if len(manifest) > 4096 or hashlib.sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text():
        raise ValueError("writer GDN5 plan failed authentication")
    cell = json.loads(manifest)
    positions = cell["positions"]
    if (cell["rank"] != rank or cell["family"] != "writer-gdn5" or cell["width"] != 6144
            or positions not in ([44], [45], [44, 45])
            or len(raw) != len(positions) * 12288 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]
            or _PACKET_ARENA[step, 1, start:stop].tolist() != [44, 45, 46, 47]
            or packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or inputs.shape != (rows, 2048) or stock.shape != (rows, 6144)
            or inputs.dtype != torch.bfloat16 or stock.dtype != torch.bfloat16):
        raise ValueError("writer GDN5 plan changed its native descriptor")
    arm = dict(step=step, slot=slot, rows=rows,
               input_sha256=[digest(row) for row in inputs[start:start + 2]],
               stock_sha256=[digest(row) for row in stock[start:start + 2]])
    frame = root / f"heldout-writer-gdn5-qkvz-{step:03}-successor-rank-{rank}-m{rows}-start{start}.json"
    if arm not in cell["arms"] or json.loads(frame.read_bytes())["weight_sha256"] != cell["weight_sha256"]:
        raise ValueError("writer GDN5 left its certified operands")
    result = stock.clone()
    replacement = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(-1, 6144).to(stock.device)
    indices = [start + position - 44 for position in positions]
    for row, value in zip(indices, replacement, strict=True):
        result[row].copy_(value)
    if (any(digest(result[row]) != digest(stock[row]) for row in range(rows) if row not in indices)
            or digest(result[indices]) != cell["canonical_sha256"]):
        raise ValueError("writer GDN5 substitution failed peer or payload fidelity")
    with (root / f"writer-gdn5-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, positions=positions,
                       canonical_sha256=cell["canonical_sha256"], peers_exact=True), stream)
    return result


""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 16),
                                   ("qkvz_in", "mixed_qkvz", " " * 12)):
        anchor = f'{indent}capture_dictionary_mlp6("qkvz", {inputs}, self.in_proj_qkvz.weight, {output}, family="writer-gdn5")'
        edit(path, anchor, anchor + f"""
{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_writer_gdn5

{indent}{output} = apply_dictionary_writer_gdn5({inputs}, {output})""")
elif sys.argv[3:] == ["--dictionary-writer-certified-projections"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_mlp6(kind, inputs, weight, output, *, family='mlp6'):"
    edit(path, anchor, "_WRITER_PROJECTION_FRAMES = set()\n\n\n" + anchor)
    observer = (new / path).read_text()
    start = observer.index(anchor)
    end = observer.index("\n\ndef ", start + len(anchor))
    capture = observer[start:end]
    updated = capture.replace(
        '    slot = _heldout_event_slot(root, packet)',
        """    writer = family in ("writer-gdn5", "writer-qsa7")
    if writer:
        event = _DICTIONARY_TOKEN45_NATIVE.get(packet["step"])
        slot = None if event is None else event[0]["slot"]
    else:
        slot = _heldout_event_slot(root, packet)""",
    ).replace('if family == "block8":\n        shapes', 'if family in ("block8", "writer-gdn5"):\n        shapes')
    updated = updated.replace('    size = 4 * (width + columns) * inputs.element_size()', """    count = 2 if writer else 4
    size = count * (width + columns) * inputs.element_size()""")
    updated = updated.replace('    if (stop - start != 4 or size > max_frame_bytes', """    if writer:
        key = family, step
        if (key in _WRITER_PROJECTION_FRAMES or len(_WRITER_PROJECTION_FRAMES) >= 8
                or _PACKET_ARENA[step, 1, start:stop].tolist() != [44, 45, 46, 47]
                or size > 32 * 1024 or packet["graph_mode"] != "NONE"):
            raise ValueError("writer projection left its sealed packet or payload bound")
    if (stop - start != 4 or size > max_frame_bytes""")
    updated = updated.replace('or name in registry or len(registry) >= limit):',
                              'or (not writer and (name in registry or len(registry) >= limit))):')
    updated = updated.replace('inputs[start:stop].detach().cpu(), stock=output[start:stop].detach().cpu()',
                              'inputs[start:start + count].detach().cpu(), stock=output[start:start + count].detach().cpu()')
    updated = updated.replace('    registry[name] = True',
                              '    if writer:\n        _WRITER_PROJECTION_FRAMES.add((family, step))\n    else:\n        registry[name] = True')
    if len(updated) < len(capture) or "start + count" not in updated or "_WRITER_PROJECTION_FRAMES.add" not in updated:
        raise ValueError("missing writer capture anchors")
    edit(path, capture, updated)
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 12),
                                   ("qkvz_in", "mixed_qkvz", " " * 8)):
        anchor = f'{indent}if self.prefix.endswith(".layers.5.linear_attn"):\n{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block5'
        edit(path, anchor, f"""{indent}if self.prefix.endswith(".layers.5.linear_attn"):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

{indent}    capture_dictionary_mlp6("qkvz", {inputs}, self.in_proj_qkvz.weight, {output}, family="writer-gdn5")
""" + anchor)
    path = "target/qsa.py"
    anchor = '            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="qsa7")'
    edit(path, anchor, anchor + '\n            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="writer-qsa7")')
elif sys.argv[3:] == ["--dictionary-writer-block-five-and-qsa-seven"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '    "gdn0.producer_qkvz_input", "gdn.producer_qkvz_input", "qsa.input", "qsa.raw-qkv",'
    edit(path, anchor, anchor + """
    *(f"gdn5.{kind}" for kind in ("qkv", "a", "b", "conv", "recurrent", "z",
                                  "normalized", "out_local", "out_reduced")),
    *(f"qsa7.{kind}" for kind in ("input", "raw-qkv", "main-query", "selected",
                                  "attention-result", "projection-input", "out_local", "out_reduced")),""")
elif sys.argv[3:] == ["--dictionary-writer-upstream-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_dictionary_token45_operand(site, tensor):"
    edit(path, anchor, """_WRITER_FRONTIER_SITES = {
    *(f"writer.exit.{layer:02d}.{kind}" for layer in range(9)
      for kind in ("residual", "block", "injection")),
    *(f"layer{layer}.{kind}" for layer in range(1, 10)
      for kind in ("input", "attention_input", "attention_result", "mlp_input", "mlp_result")),
    "gdn0.producer_qkvz_input", "gdn.producer_qkvz_input", "qsa.input", "qsa.raw-qkv",
}


def observe_dictionary_writer_frontier(site, tensor):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if (site not in _WRITER_FRONTIER_SITES or tensor is None or not directory
            or packet is None or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE):
        return
    from successor_gdn_staged_holdout import digest

    step, rank, rows = (packet[key] for key in ("step", "rank", "real_rows"))
    focus, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = focus["slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    if (stop - start != 4 or tensor.shape[0] != rows or packet["graph_mode"] != "NONE"
            or _PACKET_ARENA[step, 1, start:stop].tolist() != [44, 45, 46, 47]
            or 2 * tensor[start].numel() * tensor.element_size() > 32 * 1024):
        raise ValueError("producer frontier left its sealed geometry or payload bound")
    root = Path(directory)
    with (root / f"writer-frontier-{site}-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, site=site, positions=[44, 45],
                       sha256=[digest(row) for row in tensor[start:start + 2]]), stream)


""" + anchor)
    anchor = "    observe_dictionary_token45_operand(site, tensor)"
    edit(path, anchor, anchor + "\n    observe_dictionary_writer_frontier(site, tensor)")
    path = "target/qwen4-model.py"
    anchor = "            if captures_decoder_exit(layer_idx):"
    edit(path, anchor, """            if layer_idx < 9:
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_writer_frontier

                for name, tensor in (
                    ("residual", hidden_states), ("block", block_output), ("injection", injection)
                ):
                    observe_dictionary_writer_frontier(f"writer.exit.{layer_idx:02d}.{name}", tensor)
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-nine-to-twelve-producer-inputs"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_block6(kind, inputs, weight, output):"
    edit(path, anchor, "def capture_dictionary_gdn_producer(kind, inputs, weight, output, *, layer):")
    edit(path, 'f"dictionary-gdn6-producer-qkvz-rank-{rank}-step-{step:03}.json"',
         'f"dictionary-gdn{layer}-producer-qkvz-rank-{rank}-step-{step:03}.json"')
    anchor = '    _capture_dictionary_projection(kind, inputs, weight, output, shapes[kind], _DICTIONARY_BLOCK6_FRAMES)'
    edit(path, anchor, """    if layer == 6:
        _capture_dictionary_projection(kind, inputs, weight, output, shapes[kind], _DICTIONARY_BLOCK6_FRAMES)


def capture_dictionary_block6(kind, inputs, weight, output):
    capture_dictionary_gdn_producer(kind, inputs, weight, output, layer=6)""")
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 12),
                                   ("qkvz_in", "mixed_qkvz", " " * 8)):
        anchor = f'{indent}if self.prefix.endswith(".layers.8.linear_attn"):\n{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6'
        edit(path, anchor, f"""{indent}if self.prefix.endswith((".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn")):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn_producer

{indent}    trace_layer = int(self.prefix.split(".")[-2])
{indent}    capture_dictionary_gdn_producer("qkvz", {inputs}, self.in_proj_qkvz.weight, {output}, layer=trace_layer)
""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-nine-to-twelve-state-lineage"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "def observe_dictionary_gdn6_conv_writer(native, inputs, state, weight, bias, activation, **kwargs):",
         "def observe_dictionary_gdn6_conv_writer(native, inputs, state, weight, bias, activation, *, layer_id=6, **kwargs):")
    edit(path, 'f"dictionary-gdn6-conv-writer-rank-{rank}-step-{step:03}.json"',
         'f"dictionary-gdn{layer_id}-conv-writer-rank-{rank}-step-{step:03}.json"')
    anchor = "def apply_dictionary_gdn2_history(native, layer, inputs, state, weight, bias, activation, **kwargs):"
    edit(path, anchor, anchor + """
    if (_ACTIVE_PACKET is not None and _ACTIVE_PACKET["step"] in _DICTIONARY_TOKEN45_NATIVE
            and layer.prefix.endswith((".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn"))):
        layer_id = int(layer.prefix.split(".")[-2])
        return observe_dictionary_gdn6_conv_writer(native, inputs, state, weight, bias, activation,
                                                   layer_id=layer_id, **kwargs)""")
    anchor = 'history_sha256=digest(conv[slots[0], :, accepted - 1:accepted + 2]),'
    edit(path, anchor, """conv_index=slots[0], recurrent_index=slots[accepted - 1],
                       """ + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "                recurrent_update = partial(replay_dictionary_gdn6_recurrent, recurrent_update, layer_id=8)"
    edit(path, anchor, anchor + """
            if self.prefix.endswith((".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn")):
                from functools import partial
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_gdn4_writer

                recurrent_update = partial(observe_dictionary_gdn4_writer, recurrent_update,
                                           layer=int(self.prefix.split(".")[-2]))""")
elif sys.argv[3:] == ["--dictionary-block-nine-state-shadow"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'layer_id = 8 if layer.prefix.endswith(".layers.8.linear_attn") else 6',
         'layer_id = int(layer.prefix.split(".")[-2])')
    edit(path, 'if layer in (6, 8) and packet["real_rows"] == 4:',
         'if layer in (6, 8, 9) and packet["real_rows"] == 4:')
    edit(path, 'if layer.prefix.endswith((".layers.6.linear_attn", ".layers.8.linear_attn")):',
         'if layer.prefix.endswith((".layers.6.linear_attn", ".layers.8.linear_attn", ".layers.9.linear_attn")):')
    anchor = '    if result["both"] != _GDN6_STATE_REFERENCE[(layer_id, rank, "outputs")]:'
    edit(path, anchor, '    if layer_id == 9:\n        return live\n' + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "                recurrent_update = partial(replay_dictionary_gdn6_recurrent, recurrent_update, layer_id=8)"
    edit(path, anchor, anchor + """
            if self.prefix.endswith(".layers.9.linear_attn"):
                from functools import partial
                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_dictionary_gdn6_recurrent

                recurrent_update = partial(replay_dictionary_gdn6_recurrent, recurrent_update, layer_id=9)""")
elif sys.argv[3:] == ["--dictionary-block-nine-to-twelve-frontier"]:
    families = tuple(f"{family}{layer}." for layer in range(9, 13)
                     for family in ("layer", "gdn", "qsa"))
    prefixes = '"layer8.", "gdn8."'
    edit("gate/radiance_grouped_observer.py", prefixes + "))):",
         prefixes + ", " + ", ".join(map(json.dumps, families)) + "))):")
    anchor = "        # 1.1: Process the multi-query part"
    edit("target/qwen_gdn_linear_attn.py", anchor, """        if trace_pure_spec and self.prefix.endswith(
                (".layers.9.linear_attn", ".layers.10.linear_attn", ".layers.12.linear_attn")):
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn5_read

            trace_layer = int(self.prefix.split(".")[-2])
            capture_dictionary_gdn5_read(attn_metadata, conv_state, ssm_state, layer=trace_layer)

""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-eight-state-apply"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '        result[name] = fingerprints(output, compact[1:])\n    combined = output[0, start:stop].clone()'
    edit(path, anchor, """        result[name] = fingerprints(output, compact[1:])
        if layer_id == 8 and name == "both":
            block8_combined = output[0, start:stop].clone()
    combined = block8_combined if layer_id == 8 else output[0, start:stop].clone()""")
    edit(path, '    if layer_id == 8:\n        return live\n    if result["both"] !=',
         '    if result["both"] !=')
    edit(path, 'f"dictionary-gdn6-combined-rank-{rank}-step-{step:03}.json"',
         'f"dictionary-gdn{layer_id}-combined-rank-{rank}-step-{step:03}.json"')
elif sys.argv[3:] == ["--dictionary-block-eight-factorial"]:
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("_GDN6_STATE_REFERENCE = {}")
    stop = source.index("\n\ndef capture_dictionary_gdn5_read(", start)
    block = source[start:stop]
    revised = block.replace("_GDN6_STATE_SHADOW = {}", """_GDN6_STATE_SHADOW = {}
_GDN8_SOLO_QKV = {}""")
    revised = revised.replace(
        "    if not directory or packet is None or packet[\"real_rows\"] != 8:",
        """    layer_id = 8 if layer.prefix.endswith(".layers.8.linear_attn") else 6
    if directory and packet is not None and layer_id == 8 and packet["real_rows"] == 4:
        slot = _heldout_event_slot(Path(directory), packet)
        if slot is not None:
            from successor_gdn_staged_holdout import digest

            if slot != 0 or inputs.shape != (4, 4096) or inputs.element_size() != 2:
                raise ValueError("block-eight solo QKV scratch exceeds its descriptor")
            previous = _GDN8_SOLO_QKV.setdefault(packet["rank"], inputs.detach().cpu().clone())
            if digest(previous) != digest(inputs):
                raise ValueError("block-eight repeat solo QKV changed")
    if not directory or packet is None or packet["real_rows"] != 8:""",
    ).replace(
        '    if _ACTIVE_PACKET is not None and _ACTIVE_PACKET["step"] in _DICTIONARY_TOKEN45_NATIVE:',
        '    if (layer.prefix.endswith(".layers.6.linear_attn") and _ACTIVE_PACKET is not None\n'
        '            and _ACTIVE_PACKET["step"] in _DICTIONARY_TOKEN45_NATIVE):',
    ).replace("_GDN6_STATE_REFERENCE[rank]", "_GDN6_STATE_REFERENCE[layer_id, rank]")
    start = revised.index("    compact[1:].copy_(initial)\n    target =")
    stop = revised.index("    return stock", start)
    revised = revised[:start] + """    if layer_id == 8:
        variants = ((False, True), (True, False), (True, True))
    else:
        variants = ((False, True),)
    alternatives = {}
    for projection, history in variants:
        compact[1:].copy_(initial)
        target = compact[slot + 1, :, count - 1:count + 2]
        if history:
            if digest(target) == digest(reference):
                raise ValueError("mixed convolution history unexpectedly matches solo")
            target.copy_(reference)
        shadow_input.copy_(inputs)
        if projection:
            shadow_input[start:stop].copy_(_GDN8_SOLO_QKV[rank])
        alternative = native(shadow_input, compact, weight, bias, activation, **remap).clone()
        alternatives[projection, history] = (alternative, digest(compact[2-slot]))
    stock = native(inputs, state, weight, bias, activation, **kwargs)
    peer = (1 - slot) * 4
    if (digest(baseline) != digest(stock)
            or digest(state.index_select(0, indices.long())) != writes):
        raise ValueError("compact convolution did not reproduce native stock")
    for alternative, peer_write in alternatives.values():
        if (digest(alternative[peer:peer + 4]) != digest(stock[peer:peer + 4])
                or peer_write != digest(state[native_slots[1-slot]])):
            raise ValueError("convolution shadow changed its peer")
    key = layer_id, step
    if key in _GDN6_STATE_SHADOW or sum(item[0] == layer_id for item in _GDN6_STATE_SHADOW) >= 2:
        raise ValueError("convolution probe repeated its mixed placement")
    _GDN6_STATE_SHADOW[key] = (
        {arm: tuple(layer.rearrange_mixed_qkv(value[0])) for arm, value in alternatives.items()},
        {f"{int(arm[0])}{int(arm[1])}": [digest(row) for row in value[0][start:stop]]
         for arm, value in alternatives.items()},
        digest(reference),
    )
""" + revised[stop:]
    revised = revised.replace("def replay_dictionary_gdn6_recurrent(native, **kwargs):",
                              "def replay_dictionary_gdn6_recurrent(native, *, layer_id=6, **kwargs):")
    revised = revised.replace('    if packet["step"] in _DICTIONARY_TOKEN45_NATIVE:',
                              '    if layer_id == 6 and packet["step"] in _DICTIONARY_TOKEN45_NATIVE:')
    revised = revised.replace('(rank, "outputs")', '(layer_id, rank, "outputs")')
    start = revised.index("    alt_qkv, history_output")
    stop = revised.index("        for i, native_slot", start)
    revised = revised[:start] + """    alternatives, history_outputs, history_sha256 = _GDN6_STATE_SHADOW.pop((layer_id, step))
    for alt_qkv in alternatives.values():
        for name, tensor in zip(("q", "k", "v"), alt_qkv, strict=True):
            if tensor.shape != kwargs[name].shape or tensor.stride() != kwargs[name].stride():
                raise ValueError("GDN substitution changed recurrent operand geometry")
    stock_output, stock_writes = None, None
    peer = (1 - slot) * 4
    result = {}
    arms = [("stock", False, False, False), ("history", False, True, False),
            ("recurrent", False, False, True), ("both", False, True, True)]
    if layer_id == 8:
        arms += [("projection", True, False, False), ("projection_history", True, True, False),
                 ("projection_recurrent", True, False, True), ("all", True, True, True)]
    for name, projection, history, incoming in arms:
""" + revised[stop:]
    revised = revised.replace(
        '        call = dict(shadow, **dict(zip(("q", "k", "v"), alt_qkv, strict=True))) if history else shadow',
        """        alt_qkv = alternatives.get((projection, history))
        call = dict(shadow, **dict(zip(("q", "k", "v"), alt_qkv, strict=True))) if alt_qkv is not None else shadow""",
    )
    revised = revised.replace('f"dictionary-gdn6-factorial-', 'f"dictionary-gdn{layer_id}-factorial-')
    revised = revised.replace("history_output=history_output,", """history_output=history_outputs["01"],
                       **({"convolution_variants": history_outputs} if layer_id == 8 else {}),""")
    revised = revised.replace('    if result["both"] !=', '    if layer_id == 8:\n        return live\n    if result["both"] !=')
    edit(path, block, revised)
    for anchor, replacement in (
        ('if layer == 6 and packet["real_rows"] == 4:', 'if layer in (6, 8) and packet["real_rows"] == 4:'),
        ('_GDN6_STATE_REFERENCE.get(packet["rank"])', '_GDN6_STATE_REFERENCE.get((layer, packet["rank"]))'),
        ('_GDN6_STATE_REFERENCE[packet["rank"]]', '_GDN6_STATE_REFERENCE[layer, packet["rank"]]'),
        ('if layer.prefix.endswith(".layers.6.linear_attn"):\n        return replay_dictionary_gdn6_history',
         'if layer.prefix.endswith((".layers.6.linear_attn", ".layers.8.linear_attn")):\n        return replay_dictionary_gdn6_history'),
    ):
        edit(path, anchor, replacement)
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "                recurrent_update = partial(replay_dictionary_gdn6_recurrent, recurrent_update)"
    edit(path, anchor, anchor + """
            if self.prefix.endswith(".layers.8.linear_attn"):
                from functools import partial
                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_dictionary_gdn6_recurrent

                recurrent_update = partial(replay_dictionary_gdn6_recurrent, recurrent_update, layer_id=8)""")
elif sys.argv[3:] == ["--dictionary-block-eight-operands"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_mlp6(kind, inputs, weight, output, *, family='mlp6'):"
    edit(path, anchor, "_DICTIONARY_BLOCK8_STREAMED = {}\n\n\n" + anchor)
    anchor = '    width, columns = shapes[kind]'
    # Keep this change local to the existing synchronous capture routine.
    observer = (new / path).read_text()
    start = observer.index("def capture_dictionary_mlp6(")
    end = observer.index("\n\ndef ", start + 1)
    capture = observer[start:end]
    updated = capture.replace(anchor, """    if family == "block8":
        shapes = {"qkvz": (2048, 6144)}
""" + anchor).replace('    limit = 12 if family == "mlp6" else 8', """    limit = 12 if family == "mlp6" else 8
    if family == "block8":
        registry, limit = _DICTIONARY_BLOCK8_STREAMED, 4""").replace(
        "    if (stop - start != 4 or size > 56 * 1024",
        """    max_frame_bytes = 64 * 1024 if family == "block8" else 56 * 1024
    if (stop - start != 4 or size > max_frame_bytes""")
    if updated == capture or 'registry, limit = _DICTIONARY_BLOCK8_STREAMED, 4' not in updated:
        raise ValueError("missing existing projection capture anchors")
    edit(path, capture, updated)
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 12),
                                   ("qkvz_in", "mixed_qkvz", " " * 8)):
        anchor = f'{indent}if self.prefix.endswith(".layers.5.linear_attn"):\n{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block5'
        edit(path, anchor, f"""{indent}if self.prefix.endswith(".layers.8.linear_attn"):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

{indent}    capture_dictionary_mlp6("qkvz", {inputs}, self.in_proj_qkvz.weight, {output}, family="block8")
""" + anchor)
    anchor = "        # 1.1: Process the multi-query part"
    edit(path, anchor, """        if self.prefix.endswith(".layers.8.linear_attn") and trace_pure_spec:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn5_read

            capture_dictionary_gdn5_read(attn_metadata, conv_state, ssm_state, layer=8)

""" + anchor)
elif sys.argv[3:] == ["--dictionary-block-eight-frontier"]:
    edit("gate/radiance_grouped_observer.py",
         '"layer7.", "successor.layer7.", "qsa7."))):',
         '"layer7.", "successor.layer7.", "qsa7.", "layer8.", "gdn8."))):')
    anchor = '            observe_target_layer("layer8.input", hidden_states)'
    edit("target/qwen4-model.py", anchor, anchor + """
            if prev_block_output is not None:
                observe_target_layer("layer8.carried_block", prev_block_output)
            if prev_injection is not None:
                observe_target_layer("layer8.carried_injection", prev_injection)""")
elif sys.argv[3:] == ["--dictionary-block-seven-qsa-apply"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '                       live_cache_written=False, solo=plan["solo_attention"], variants=variants), stream)'
    edit(path, anchor, anchor + """
    if variants["both"] != plan["solo_attention"]:
        raise ValueError("QSA7 corrected attention failed solo parity")
    observe_target_layer("qsa7.cache-stock-attention", stock.flatten(1))
    stock[start:stop].copy_(output[start:stop])
    if [digest(row) for row in stock[start:stop]] != plan["solo_attention"]:
        raise ValueError("QSA7 effective attention did not receive the authenticated focal rows")
    with (root / f"dictionary-qsa7-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, effective=variants["both"],
                       peers_exact=True, live_cache_written=False), stream)""")
    edit(path, 'else {"qkv": (2048, 4608)}', 'else {"qkv": (2048, 4608), "out": (2048, 2048)}')
    edit(path, 'limit = 12 if family == "mlp6" else 4', 'limit = 12 if family == "mlp6" else 8')
    edit(path, '{f"qkv-{step:03}" for step in _DICTIONARY_PLACEMENTS}:',
         '{f"{kind}-{step:03}" for step in _DICTIONARY_PLACEMENTS for kind in ("qkv", "out")}:')
    anchor = '            observe_target_layer("qsa7.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            capture_dictionary_mlp6("out", input_parallel, self.weight, output_parallel, family="qsa7")""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-seven-qsa-factorial":
    plan = Path(sys.argv[4])
    payloads = {}
    for rank in (0, 1):
        prefix = f"qsa7-factorial-rank{rank}"
        manifest, raw = (plan / f"{prefix}.manifest").read_bytes(), (plan / f"{prefix}.raw").read_bytes()
        if not 0 < len(manifest) <= 32768 or not 0 < len(raw) <= 65536:
            raise ValueError("block-seven QSA factorial payload outside guard")
        payloads.update({f"{prefix}.manifest": manifest, f"{prefix}.raw": raw,
                         f"{prefix}.seal": hashlib.sha256(manifest).hexdigest().encode()})
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        os.chown(file, *owner)
        records.append(file)
    edit("gate/run_resident_panels.py", '"block6-gate-up-rank1.seal"}:',
         '"block6-gate-up-rank1.seal", ' + ", ".join(map(json.dumps, payloads)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def capture_dictionary_qsa3_writer(")
    stop = source.index("\n\ndef capture_dictionary_qsa3_cache", start + 1)
    block = source[start:stop]
    updated = (block.replace("metadata, indexer, qkv):", "metadata, indexer, qkv, *, number=3):")
               .replace("def drain_dictionary_qsa3_writers(root):", "def drain_dictionary_qsa3_writers(root, *, number=3):")
               .replace("_DICTIONARY_QSA3_WRITERS", "registry")
               .replace("    num_tokens = metadata.num_actual_tokens",
                        "    registry = _DICTIONARY_QSA3_WRITERS if number == 3 else _DICTIONARY_QSA7_WRITERS\n    num_tokens = metadata.num_actual_tokens")
               .replace('    with (root / f"dictionary-qsa3-writers-', '    registry = _DICTIONARY_QSA3_WRITERS if number == 3 else _DICTIONARY_QSA7_WRITERS\n    with (root / f"dictionary-qsa{number}-writers-'))
    edit(path, block, updated)
    edit(path, "_DICTIONARY_QSA3_WRITERS = {}", "_DICTIONARY_QSA3_WRITERS = {}\n_DICTIONARY_QSA7_WRITERS = {}")
    anchor = "        drain_dictionary_qsa3_writers(root)"
    edit(path, anchor, anchor + "\n        drain_dictionary_qsa3_writers(root, number=7)")
    anchor = "def capture_dictionary_qsa7_read(query, keys, values, logical, table, owners, output):"
    edit(path, anchor, """def replay_dictionary_qsa7_factorial(native, query, keys, values, logical, table, owners, stock):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["real_rows"] != 8:
        return
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step = packet["rank"], packet["step"]
    start, stop = packet["query_starts"][slot:slot + 2]
    prefix = root / f"qsa7-factorial-rank{rank}"
    manifest = prefix.with_suffix(".manifest").read_bytes()
    if len(manifest) > 32768 or hashlib.sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text():
        raise ValueError("QSA7 factorial manifest seal changed")
    plan = json.loads(manifest)
    cache = json.loads((root / f"dictionary-qsa7-cache-rank-{rank}-step-{step:03}.json").read_bytes())
    capture = [{key: row[key] for key in ("position", "logical", "hashes")} for row in cache["selected"]]
    if (rank != plan["rank"] or dict(slot=slot, rows=8, captures=capture) not in plan["arms"]
            or [row["position"] for row in capture] != plan["positions"]):
        raise ValueError("QSA7 factorial did not reproduce the frozen query, cache, selection and output")
    pages, page_size, heads, width = keys.shape
    if (packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing() or stop - start != 4
            or page_size != plan["page_size"] or str(keys.dtype) != plan["dtype"]
            or query.shape != stock.shape or list(query[start:stop].shape) != plan["query_shape"]
            or keys.shape != values.shape or keys.element_size() != 1 or [heads, width] != plan["cache_shape"]
            or table.ndim != 2 or table.shape[0] < 2 or table.numel() * table.element_size() > 1024**2
            or any(x not in (0, 1) for x in owners.tolist()) or int(logical.max().item()) >= page_size):
        raise ValueError("QSA7 factorial cache geometry changed")
    source = table[:2, 0].long()
    if any(not 0 <= i < pages for i in source.tolist()):
        raise ValueError("QSA7 factorial source page is invalid")
    span = 2 * page_size * heads * width * (keys.element_size() + values.element_size())
    if not 0 < span <= 8 * 1024**2:
        raise ValueError("QSA7 factorial page allocation exceeds the guard")
    sk = keys.view(torch.uint8).index_select(0, source).view(keys.dtype)
    sv = values.view(torch.uint8).index_select(0, source).view(values.dtype)
    mapping = torch.full_like(table, -1)
    mapping[:2, 0] = torch.arange(2, dtype=table.dtype, device=table.device)
    output = torch.empty_like(stock)
    native(query, sk, sv, logical, mapping, owners, output)
    if digest(output) != digest(stock):
        raise ValueError("QSA7 factorial compact stock output mismatch")
    query_bytes = query[start:stop].numel() * query.element_size()
    cache_bytes = heads * width
    payload = prefix.with_suffix(".raw").read_bytes()
    if len(payload) != query_bytes + 2 * cache_bytes:
        raise ValueError("QSA7 factorial reference size changed")
    q = torch.frombuffer(bytearray(payload[:query_bytes]), dtype=torch.bfloat16).reshape(plan["query_shape"])
    k = torch.frombuffer(bytearray(payload[query_bytes:query_bytes + cache_bytes]), dtype=torch.uint8).reshape(heads, width)
    v = torch.frombuffer(bytearray(payload[-cache_bytes:]), dtype=torch.uint8).reshape(heads, width)
    if [digest(t) for t in (q, k, v)] != [plan[f"{name}_sha256"] for name in ("query", "key", "value")]:
        raise ValueError("QSA7 factorial reference bytes failed authentication")
    substituted_query = torch.empty_strided(query.shape, query.stride(), dtype=query.dtype, device=query.device)
    substituted_query.copy_(query)
    substituted_query[start:stop].copy_(q)
    variants = {}
    for name in ("query", "cache", "both"):
        if name == "cache":
            sk.view(torch.uint8)[slot, 45].copy_(k)
            sv.view(torch.uint8)[slot, 45].copy_(v)
        actual_query = query if name == "cache" else substituted_query
        native(actual_query, sk, sv, logical, mapping, owners, output)
        if digest(output[:start]) != digest(stock[:start]) or digest(output[stop:]) != digest(stock[stop:]):
            raise ValueError("QSA7 factorial altered the peer output")
        variants[name] = [digest(row) for row in output[start:stop]]
    with (root / f"dictionary-qsa7-factorial-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, stock_exact=True, peers_exact=True,
                       live_cache_written=False, solo=plan["solo_attention"], variants=variants), stream)


def capture_dictionary_qsa7_producer(inputs, packed):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if not directory or packet is None or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE:
        return
    from successor_gdn_staged_holdout import digest

    step, rank, rows = (packet[key] for key in ("step", "rank", "real_rows"))
    focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = focal["slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    if inputs.shape != (rows, 2048) or packed.shape != (rows, 4608) or stop - start != 4:
        raise ValueError("QSA7 producer projection geometry changed")
    stem = Path(directory) / f"dictionary-qsa7-producer-rank-{rank}-step-{step:03}.json"
    with stem.open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot,
                       inputs=[digest(row) for row in inputs[start:start + 2]],
                       packed=[digest(row) for row in packed[start:start + 2]]), stream)


""" + anchor)
    path = "target/qsa.py"
    anchor = '            capture_dictionary_qsa7_read(query[:num_tokens], key_cache, value_cache, logical_indices,\n                                         attn_metadata.block_table, token_to_req, output[:num_tokens])'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_dictionary_qsa7_factorial

            replay_dictionary_qsa7_factorial(qsa_sparse_paged_attention, query[:num_tokens], key_cache, value_cache,
                                              logical_indices, attn_metadata.block_table, token_to_req, output[:num_tokens])""")
    anchor = '            capture_dictionary_qsa3_writer(self, main_metadata, indexer_metadata, qkv)'
    edit(path, anchor, anchor + """
        if ".layers.7." in self.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa3_writer

            capture_dictionary_qsa3_writer(self, main_metadata, indexer_metadata, qkv, number=7)""")
    anchor = '            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="qsa7")'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa7_producer

            capture_dictionary_qsa7_producer(hidden_states, qkv)""")
elif sys.argv[3:] == ["--dictionary-block-seven-qsa-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def capture_dictionary_mlp6(")
    stop = source.index("\n\ndef ", start + 1)
    block = source[start:stop]
    updated = (block.replace("def capture_dictionary_mlp6(kind, inputs, weight, output):",
                             "def capture_dictionary_mlp6(kind, inputs, weight, output, *, family='mlp6'):")
               .replace("width, columns = _DICTIONARY_MLP_PROJECTIONS[kind]",
                        'shapes = _DICTIONARY_MLP_PROJECTIONS if family == "mlp6" else {"qkv": (2048, 4608)}\n    width, columns = shapes[kind]')
               .replace('size > 32 * 1024', 'size > 56 * 1024')
               .replace('or name in _DICTIONARY_MLP6_FRAMES or len(_DICTIONARY_MLP6_FRAMES) >= 12',
                        'or name in registry or len(registry) >= limit')
               .replace('    size = ', '    registry = _DICTIONARY_MLP6_FRAMES if family == "mlp6" else _DICTIONARY_QSA7_STREAMED\n    limit = 12 if family == "mlp6" else 4\n    size = ')
               .replace('f"heldout-mlp6-{name}', 'f"heldout-{family}-{name}')
               .replace('_DICTIONARY_MLP6_FRAMES[name] = True', 'registry[name] = True'))
    edit(path, block, updated)
    anchor = "_DICTIONARY_MLP6_FRAMES = {}"
    edit(path, anchor, anchor + """
_DICTIONARY_QSA7_STREAMED = {}
_DICTIONARY_QSA7_READS = set()


def capture_dictionary_qsa7_read(query, keys, values, logical, table, owners, output):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None:
        return
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    if (stop - start != 4 or packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or logical.shape[0] != rows or query.shape != output.shape or query.shape[0] != rows
            or keys.ndim != 4 or keys.shape != values.shape or keys.dtype != values.dtype
            or keys.element_size() != 1 or keys.shape[-1] != query.shape[-1]
            or step in _DICTIONARY_QSA7_READS or len(_DICTIONARY_QSA7_READS) >= 4):
        raise ValueError("QSA7 read capture exceeded its sealed scope")
    pages, page_size, heads, width = keys.shape
    bound = 4 * (2 * 64 * heads * width + 2 * query[0].numel() * query.element_size())
    if bound > 1024**2:
        raise ValueError("QSA7 streamed cache exceeds the capture bound")
    frames, records = [], []
    for focal in range(start, stop):
        owner = int(owners[focal].item())
        selected = [i for i in logical[focal].tolist() if i >= 0]
        position = int(_PACKET_ARENA[step, 1, focal].item())
        if (owner != slot or not 0 <= owner < table.shape[0]
                or not 0 < len(selected) <= 64 or len(set(selected)) != len(selected)
                or max(selected) > position or max(selected) // page_size >= table.shape[1]):
            raise ValueError("QSA7 selected token is outside its sealed owner history")
        indexes = torch.tensor(selected, dtype=torch.long, device=keys.device)
        physical = table[owner].index_select(0, indexes // page_size).long()
        coords = physical.tolist()
        if not all(0 <= i < pages for i in coords):
            raise ValueError("QSA7 selected page is outside its native cache")
        offset = indexes % page_size
        frame = dict(query=query[focal].detach().cpu(), stock=output[focal].detach().cpu(),
                     key=keys.view(torch.uint8)[physical, offset].cpu(),
                     value=values.view(torch.uint8)[physical, offset].cpu())
        frames.append(frame)
        records.append(dict(position=position, owner=owner, logical=selected, physical_pages=coords,
                            hashes={name: digest(value) for name, value in frame.items()}))
    stem = root / f"dictionary-qsa7-cache-rank-{rank}-step-{step:03}"
    with open(stem.with_suffix(".pt"), "xb", opener=_open_private_capture) as stream:
        torch.save(frames, stream)
    with stem.with_suffix(".json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, rows=rows, page_size=page_size,
                       dtype=str(keys.dtype), selected=records), stream)
    _DICTIONARY_QSA7_READS.add(step)
""")
    anchor = '        if set(_DICTIONARY_MLP6_FRAMES) != {'
    edit(path, anchor, """        if set(_DICTIONARY_QSA7_STREAMED) != {f"qkv-{step:03}" for step in _DICTIONARY_PLACEMENTS}:
            raise ValueError("missing authenticated QSA7 projection captures")
        if _DICTIONARY_QSA7_READS != set(_DICTIONARY_PLACEMENTS):
            raise ValueError("missing authenticated QSA7 cache reads")
""" + anchor)
    path = "target/qsa.py"
    anchor = '            capture_qsa_operands(7, hidden_states, self.qkv_proj.weight, qkv, kind="qkv")'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6

            capture_dictionary_mlp6("qkv", hidden_states, self.qkv_proj.weight, qkv, family="qsa7")""")
    anchor = '        if ".layers.3." in layer.layer_name:\n            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa3_cache'
    edit(path, anchor, """        if ".layers.7." in layer.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa7_read

            capture_dictionary_qsa7_read(query[:num_tokens], key_cache, value_cache, logical_indices,
                                         attn_metadata.block_table, token_to_req, output[:num_tokens])
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-six-mlp-apply":
    plan = Path(sys.argv[4])
    source_prefix = plan / "mlp6-gate-up-rank1"
    manifest, raw = source_prefix.with_suffix(".manifest").read_bytes(), source_prefix.with_suffix(".raw").read_bytes()
    if len(manifest) > 4096 or len(raw) != 4 * 512 * 2:
        raise ValueError("block-six shared gate-up payload outside guard")
    prefix = "block6-gate-up-rank1"
    payloads = {f"{prefix}.manifest": manifest, f"{prefix}.raw": raw,
                f"{prefix}.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        os.chown(file, *owner)
        records.append(file)
    edit("gate/run_resident_panels.py", '"block6-out-rank1.seal"}:',
         '"block6-out-rank1.seal", ' + ", ".join(map(json.dumps, payloads)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def apply_dictionary_gdn5_qkvz(")
    stop = source.index("\n\ndef ", start + 1)
    block = source[start:stop]
    updated = block.replace('{"qkvz": 6144, "out": 2048}', '{"qkvz": 6144, "out": 2048, "gate-up": 512}')
    anchor = '    with (root / f"dictionary-gdn{layer}-{kind}-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:'
    updated = updated.replace(anchor, """    if kind == "gate-up" and digest(result[start:start + 3]) != digest(stock[start:start + 3]):
        raise ValueError("block-six shared gate-up correction escaped token 49")
""" + anchor)
    if updated == block or anchor not in updated:
        raise ValueError("missing packed projection application anchor")
    edit(path, block, updated)
    anchor = "def capture_dictionary_mlp6(kind, inputs, weight, output):"
    edit(path, anchor, """def dictionary_mlp6_target_rank():
    if _ACTIVE_PACKET is not None and _observer_directory():
        return _ACTIVE_PACKET["rank"]
    return None


""" + anchor)
    edit(path, '"mlp6.", "attn_hc6.", "mlp_hc6."))):',
         '"mlp6.", "attn_hc6.", "mlp_hc6.", "layer7.", "successor.layer7.", "qsa7."))):')
    anchor = '                    capture_dictionary_mlp6(kind, inputs[0], module.weight, projected)'
    edit("target/qwen4-model.py", anchor, anchor + """
                    if kind == "gate-up":
                        from vllm.v1.worker.gpu.radiance_grouped_observer import (
                            apply_dictionary_gdn5_qkvz, dictionary_mlp6_target_rank,
                        )

                        if dictionary_mlp6_target_rank() == 1:
                            effective = apply_dictionary_gdn5_qkvz(
                                inputs[0], module.weight, projected, layer=6, kind="gate-up")
                            observe_target_layer("mlp6.gate-up.effective", effective)
                            if effective is not projected:
                                return (effective, *output[1:]) if isinstance(output, tuple) else effective""")
elif sys.argv[3:] == ["--dictionary-block-six-mlp-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"layer6.", "gdn6.", "successor.layer6."))):',
         '"layer6.", "gdn6.", "successor.layer6.", "mlp6.", "attn_hc6.", "mlp_hc6."))):')
    anchor = "def capture_dictionary_block6(kind, inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_MLP6_FRAMES = {}


def capture_dictionary_mlp6(kind, inputs, weight, output):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None:
        return
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return
    import torch
    from successor_gdn_staged_holdout import digest

    step, rank, rows = (packet[key] for key in ("step", "rank", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    width, columns = _DICTIONARY_MLP_PROJECTIONS[kind]
    name = f"{kind}-{step:03}"
    size = 4 * (width + columns) * inputs.element_size()
    if (stop - start != 4 or size > 32 * 1024 or inputs.shape != (rows, width)
            or output.shape != (rows, columns) or weight.shape != (columns, width)
            or any(t.dtype != torch.bfloat16 for t in (inputs, weight, output))
            or name in _DICTIONARY_MLP6_FRAMES or len(_DICTIONARY_MLP6_FRAMES) >= 12):
        raise ValueError("block-six shared projection exceeded its descriptor or capture bound")
    frame = dict(input=inputs[start:stop].detach().cpu(), stock=output[start:stop].detach().cpu())
    record = dict(rank=rank, step=step, rows=rows, focal_start=start, owner=packet["owners"][slot],
                  input_sha256=digest(frame["input"]), stock_sha256=digest(frame["stock"]))
    digester = hashlib.sha256()
    for chunk in weight.split(128):
        digester.update(chunk.detach().cpu().contiguous().view(torch.uint8).numpy())
    record["weight_sha256"] = digester.hexdigest()
    stem = root / f"heldout-mlp6-{name}-successor-rank-{rank}-m{rows}-start{start}"
    with open(stem.with_suffix(".pt"), "xb", opener=_open_private_capture) as stream:
        torch.save(frame, stream)
    with stem.with_suffix(".json").open("x") as stream:
        json.dump(record, stream)
    _DICTIONARY_MLP6_FRAMES[name] = True


""" + anchor)
    anchor = '        _drain_successor_projection_frames(\n            root, "heldout-block6", _DICTIONARY_BLOCK6_FRAMES,'
    edit(path, anchor, """        if set(_DICTIONARY_MLP6_FRAMES) != {
            f"{kind}-{step:03}" for step in _DICTIONARY_PLACEMENTS for kind in _DICTIONARY_MLP_PROJECTIONS
        }:
            raise ValueError("missing authenticated block-six shared projections")
""" + anchor)
    edit("target/hyperconnection.py", 'for layer in (2, 3, 4, 5) for branch in ("attn", "mlp")',
         'for layer in (2, 3, 4, 5, 6) for branch in ("attn", "mlp")')
    path = "target/qwen4-model.py"
    anchor = '        if prefix.endswith(".layers.18.mlp"):'
    edit(path, anchor, """        if prefix.endswith(".layers.6.mlp"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_mlp6, observe_target_layer

            def capture_projection(kind):
                def observe(module, inputs, output):
                    projected = output[0] if isinstance(output, tuple) else output
                    observe_target_layer(f"mlp6.{kind}.input", inputs[0])
                    observe_target_layer(f"mlp6.{kind}.output", projected)
                    capture_dictionary_mlp6(kind, inputs[0], module.weight, projected)
                return observe

            if self.shared_expert is not None:
                self.shared_expert.gate_up_proj.register_forward_hook(capture_projection("gate-up"))
                self.shared_expert.down_proj.register_forward_hook(capture_projection("down"))
                self.shared_expert.expert_gate.register_forward_hook(capture_projection("gate"))
""" + anchor)
    path = "target/moe_runner.py"
    anchor = '            observe_target_layer("successor.layer3.moe.router_logits", router_logits)'
    edit(path, anchor, anchor + """
        if self.layer_name.endswith(".layers.6.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp6.router_input", hidden_states)
            observe_target_layer("mlp6.router_logits", router_logits)""")
    anchor = '                observe_target_layer("mlp1.topk_weights", topk_weights)'
    edit(path, anchor, anchor + """
            if self.layer_name.endswith(".layers.6.mlp.experts"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer("mlp6.topk_ids", topk_ids)
                observe_target_layer("mlp6.topk_weights", topk_weights)""")
    anchor = '        if self.layer_name.endswith(".layers.18.mlp.experts"):'
    edit(path, anchor, """        if self.layer_name.endswith(".layers.6.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp6.routed_before_combine", fused_output)
            if shared_output is not None:
                observe_target_layer("mlp6.shared_before_combine", shared_output)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-six-output":
    plan = Path(sys.argv[4])
    payloads = {}
    for rank in (0, 1):
        prefix = f"block6-out-rank{rank}"
        manifest, raw = (plan / f"{prefix}.manifest").read_bytes(), (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 2048 * 2:
            raise ValueError("block-six output payload outside guard")
        payloads.update({f"{prefix}.manifest": manifest, f"{prefix}.raw": raw,
                         f"{prefix}.seal": hashlib.sha256(manifest).hexdigest().encode()})
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        os.chown(file, *owner)
        records.append(file)
    edit("gate/run_resident_panels.py", '"block6-qkvz-rank1.seal"}:',
         '"block6-qkvz-rank1.seal", ' + ", ".join(map(json.dumps, payloads)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def apply_dictionary_gdn5_qkvz(")
    stop = source.index("\n\ndef ", start + 1)
    block = source[start:stop]
    updated = (block.replace("*, layer=5):", "*, layer=5, kind='qkvz'):")
               .replace('f"block{layer}-qkvz-rank{rank}"', 'f"block{layer}-{kind}-rank{rank}"')
               .replace('key = (layer, rank)', 'key = (layer, kind, rank)')
               .replace("    rank, step, rows = ", '    width = {"qkvz": 6144, "out": 2048}[kind]\n    rank, step, rows = ', 1)
               .replace("(6144, 2048)", "(width, 2048)").replace("(rows, 6144)", "(rows, width)")
               .replace("4 * 6144 * 2", "4 * width * 2").replace("reshape(4, 6144)", "reshape(4, width)")
               .replace('f"dictionary-gdn{layer}-qkvz-apply-rank-', 'f"dictionary-gdn{layer}-{kind}-apply-rank-'))
    edit(path, block, updated)
    anchor = '            capture_dictionary_block6("out", input_parallel, self.weight, output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

            output_parallel = apply_dictionary_gdn5_qkvz(
                input_parallel, self.weight, output_parallel, layer=6, kind="out")""")
    anchor = "def capture_dictionary_block6(kind, inputs, weight, output):"
    edit(path, anchor, anchor + """
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if kind == "qkvz" and directory and packet is not None and packet["step"] in _DICTIONARY_TOKEN45_NATIVE:
        from successor_gdn_staged_holdout import digest

        step, rank = packet["step"], packet["rank"]
        focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
        slot = focal["slot"]
        start, stop = packet["query_starts"][slot:slot + 2]
        if stop - start != 4 or inputs.shape != (packet["real_rows"], 2048) or output.shape != (packet["real_rows"], 6144):
            raise ValueError("unexpected block-six producer projection frame")
        path = Path(directory) / f"dictionary-gdn6-producer-qkvz-rank-{rank}-step-{step:03}.json"
        with path.open("x") as stream:
            json.dump(dict(rank=rank, step=step, slot=slot, storage=weight.data_ptr(),
                           stride=weight.stride(), inputs=[digest(row) for row in inputs[start:start + 2]],
                           qkv=[digest(row[:4096]) for row in output[start:start + 2]],
                           z=[digest(row[4096:]) for row in output[start:start + 2]]), stream)""")
elif sys.argv[3:] == ["--dictionary-block-six-state-apply"]:
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def observe_dictionary_gdn4_writer(")
    stop = source.index("\n\ndef ", start + 1)
    block = source[start:stop]
    updated = (block.replace("def observe_dictionary_gdn4_writer(native, **kwargs):",
                             "def observe_dictionary_gdn4_writer(native, *, layer=4, **kwargs):")
               .replace('if packet["real_rows"] == 4:', 'if layer == 4 and packet["real_rows"] == 4:')
               .replace('f"dictionary-gdn4-writer-rank-', 'f"dictionary-gdn{layer}-writer-rank-'))
    edit(path, block, updated)
    source = (new / path).read_text()
    start = source.index("def replay_dictionary_gdn6_recurrent(")
    stop = source.index("\n\ndef ", start + 1)
    block = source[start:stop]
    updated = block.replace("    slot = _heldout_event_slot(root, packet)", """    if packet["step"] in _DICTIONARY_TOKEN45_NATIVE:
        return observe_dictionary_gdn4_writer(native, layer=6, **kwargs)
    slot = _heldout_event_slot(root, packet)""", 1)
    updated = updated.replace('    live = native(**kwargs)',
                              '    combined = output[0, start:stop].clone()\n    live = native(**kwargs)', 1)
    updated = updated.replace('    return live', """    if result["both"] != _GDN6_STATE_REFERENCE[(rank, "outputs")]:
        raise ValueError("block-six combined state correction failed solo parity")
    effective = live[0].clone()
    effective[0, start:stop].copy_(combined)
    peer_exact = digest(effective[0, peer:peer + 4]) == digest(live[0][0, peer:peer + 4])
    if not peer_exact or [digest(row) for row in effective[0, start:stop]] != result["both"]["output"]:
        raise ValueError("block-six combined output did not preserve peer or canonical rows")
    with (root / f"dictionary-gdn6-combined-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, peer_exact=True, native_writes_preserved=True,
                       output=result["both"]["output"]), stream)
    return effective, live[1]""")
    edit(path, block, updated)
    anchor = "def replay_dictionary_gdn6_history(native, layer, inputs, state, weight, bias, activation, **kwargs):"
    edit(path, anchor, """def observe_dictionary_gdn6_conv_writer(native, inputs, state, weight, bias, activation, **kwargs):
    from successor_gdn_staged_holdout import digest

    packet = _ACTIVE_PACKET
    step, rank = packet["step"], packet["rank"]
    focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = focal["slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    indices, counts = kwargs["conv_state_indices"], kwargs["num_accepted_tokens"]
    cache_index, accepted = int(indices[slot].item()), int(counts[slot].item())
    if (stop - start != 4 or inputs.shape != (packet["real_rows"], 4096)
            or state.shape[1:] != (4096, 6) or not 0 < cache_index < state.shape[0]
            or not 1 <= accepted <= 4):
        raise ValueError("unexpected block-six producer convolution coordinates")
    before = digest(state[cache_index, :, accepted - 1:accepted + 2])
    packed = [digest(row) for row in inputs[start:start + 2]]
    output = native(inputs, state, weight, bias, activation, **kwargs)
    windows = [digest(state[cache_index, :, i:i + 3]) for i in range(4)]
    root = Path(_observer_directory())
    with (root / f"dictionary-gdn6-conv-writer-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, cache_index=cache_index, accepted=accepted,
                       consumed_history_sha256=before, packed=packed,
                       output=[digest(row) for row in output[start:start + 2]], windows=windows), stream)
    return output


""" + anchor + """
    if _ACTIVE_PACKET is not None and _ACTIVE_PACKET["step"] in _DICTIONARY_TOKEN45_NATIVE:
        return observe_dictionary_gdn6_conv_writer(native, inputs, state, weight, bias, activation, **kwargs)""")
elif sys.argv[3:] == ["--dictionary-block-six-state-factorial"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_gdn5_read(metadata, conv, recurrent, *, layer=5):"
    edit(path, anchor, """_GDN6_STATE_REFERENCE = {}
_GDN6_STATE_SHADOW = {}


def replay_dictionary_gdn6_history(native, layer, inputs, state, weight, bias, activation, **kwargs):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["real_rows"] != 8:
        return native(inputs, state, weight, bias, activation, **kwargs)
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return native(inputs, state, weight, bias, activation, **kwargs)
    from successor_gdn_staged_holdout import digest
    import torch

    step, rank = packet["step"], packet["rank"]
    start, stop = packet["query_starts"][slot:slot + 2]
    count, reference, _ = _GDN6_STATE_REFERENCE[rank]
    indices = kwargs["conv_state_indices"]
    native_slots = indices.tolist()
    if (torch.cuda.is_current_stream_capturing() or stop - start != 4 or inputs.shape != (8, 4096)
            or inputs.stride() not in ((4096, 1), (6144, 1))
            or state.shape[1:] != (4096, 6) or state.stride()[1:] not in ((6, 1), (1, 4096))
            or inputs.dtype != torch.bfloat16 or state.dtype != torch.bfloat16
            or bias is not None or activation != "silu" or kwargs["max_query_len"] != 4
            or kwargs["query_start_loc"][:3].tolist() != packet["query_starts"]
            or int(kwargs["num_accepted_tokens"][slot].item()) != count
            or len(set(native_slots)) != 2 or not all(0 < i < state.shape[0] for i in native_slots)):
        raise ValueError("block-six compact convolution descriptor changed")
    span = 1 + sum((n - 1) * stride for n, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    if span != 24576 or 3 * span * state.element_size() > 144 * 1024:
        raise ValueError("block-six compact convolution exceeds allocation guard")
    compact = torch.empty_strided((3, 4096, 6), (span, *state.stride()[1:]),
                                  dtype=state.dtype, device=state.device).zero_()
    initial = state.index_select(0, indices.long())
    compact[1:].copy_(initial)
    remap = dict(kwargs, conv_state_indices=torch.arange(
        1, 3, dtype=indices.dtype, device=indices.device))
    shadow_input = torch.empty_strided(inputs.shape, inputs.stride(), dtype=inputs.dtype, device=inputs.device)
    shadow_input.copy_(inputs)
    baseline = native(shadow_input, compact, weight, bias, activation, **remap).clone()
    writes = digest(compact[1:])
    compact[1:].copy_(initial)
    target = compact[slot + 1, :, count - 1:count + 2]
    if digest(target) == digest(reference):
        raise ValueError("block-six mixed convolution history unexpectedly matches the solo reference")
    target.copy_(reference)
    shadow_input.copy_(inputs)
    alternative = native(shadow_input, compact, weight, bias, activation, **remap).clone()
    stock = native(inputs, state, weight, bias, activation, **kwargs)
    peer = (1 - slot) * 4
    checks = dict(stock_output=digest(baseline) == digest(stock),
                  stock_writes=digest(state.index_select(0, indices.long())) == writes,
                  peer_output=digest(alternative[peer:peer + 4]) == digest(stock[peer:peer + 4]),
                  peer_write=digest(compact[2-slot]) == digest(state[native_slots[1-slot]]))
    if not all(checks.values()):
        raise ValueError(f"block-six convolution shadow controls failed: {checks}")
    if step in _GDN6_STATE_SHADOW or len(_GDN6_STATE_SHADOW) >= 2:
        raise ValueError("block-six convolution probe repeated its mixed placement")
    _GDN6_STATE_SHADOW[step] = (tuple(layer.rearrange_mixed_qkv(alternative)),
                                [digest(row) for row in alternative[start:stop]],
                                digest(reference))
    return stock


def replay_dictionary_gdn6_recurrent(native, **kwargs):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None:
        return native(**kwargs)
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return native(**kwargs)
    from successor_gdn_staged_holdout import digest
    import torch

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    state, indices = kwargs["initial_state"], kwargs["ssm_state_indices"]
    count, _, reference = _GDN6_STATE_REFERENCE[rank]
    if (torch.cuda.is_current_stream_capturing() or stop - start != 4
            or state.shape[1:] != (16, 128, 128) or state.stride()[1:] != (16384, 128, 1)
            or state.dtype != torch.float32 or not kwargs["inplace_final_state"]
            or int(kwargs["num_accepted_tokens"][slot].item()) != count
            or kwargs["cu_seqlens"].tolist() != packet["query_starts"]
            or indices.shape != (rows // 4, 4)):
        raise ValueError("block-six recurrent state replay descriptor changed")
    native_slots = indices.reshape(-1).tolist()
    if len(set(native_slots)) != rows or not all(0 < i < state.shape[0] for i in native_slots):
        raise ValueError("block-six recurrent replay requires disjoint native slots")

    def fingerprints(output, cache):
        return dict(output=[digest(row) for row in output[0, start:stop]],
                    written=[digest(cache[i]) for i in range(start, stop)])

    if rows == 4:
        result = native(**kwargs)
        solo = fingerprints(result[0], [state[i] for i in native_slots])
        previous = _GDN6_STATE_REFERENCE.get((rank, "outputs"))
        if previous is not None and solo != previous:
            raise ValueError("block-six repeated solo recurrent output or state writes changed")
        _GDN6_STATE_REFERENCE[(rank, "outputs")] = solo
        return result

    span = 1 + sum((n - 1) * stride for n, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    if rows != 8 or span != 262144 or 9 * span * state.element_size() > 9 * 1024**2:
        raise ValueError("block-six recurrent compact allocation exceeds research guard")
    compact = torch.empty_strided((9, *state.shape[1:]), (span, *state.stride()[1:]),
                                  dtype=state.dtype, device=state.device)
    compact[0].zero_()
    shadow = dict(kwargs, initial_state=compact, ssm_state_indices=torch.arange(
        1, 9, dtype=indices.dtype, device=indices.device).reshape(2, 4))
    alt_qkv, history_output, history_sha256 = _GDN6_STATE_SHADOW.pop(step)
    for name, tensor in zip(("q", "k", "v"), alt_qkv, strict=True):
        if tensor.shape != kwargs[name].shape or tensor.stride() != kwargs[name].stride():
            raise ValueError("block-six history substitution changed recurrent operand geometry")
    stock_output, stock_writes = None, None
    peer = (1 - slot) * 4
    result = {}
    for name, history, incoming in (("stock", False, False), ("history", True, False),
                                    ("recurrent", False, True), ("both", True, True)):
        for i, native_slot in enumerate(native_slots, 1):
            compact[i].copy_(state[native_slot])
        if incoming:
            destination = compact[start + count]
            if digest(destination) == digest(reference):
                raise ValueError("block-six mixed recurrent input unexpectedly equals the solo state")
            destination.copy_(reference)
        call = dict(shadow, **dict(zip(("q", "k", "v"), alt_qkv, strict=True))) if history else shadow
        output, _ = native(**call)
        peer_output = digest(output[0, peer:peer + 4])
        writes = [digest(item) for item in compact[1:]]
        if name == "stock":
            stock_output, stock_writes = digest(output), writes
            stock_peer = peer_output
        elif peer_output != stock_peer or writes[peer:peer + 4] != stock_writes[peer:peer + 4]:
            raise ValueError("block-six state substitution changed a peer output or write")
        result[name] = fingerprints(output, compact[1:])
    live = native(**kwargs)
    if digest(live[0]) != stock_output or [digest(state[i]) for i in native_slots] != stock_writes:
        raise ValueError("block-six compact recurrence did not reproduce the stock native path")
    with (root / f"dictionary-gdn6-factorial-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, stock_exact=True, peers_exact=True,
                       history_output=history_output, solo_history_sha256=history_sha256,
                       solo_recurrent_input_sha256=digest(reference),
                       solo=_GDN6_STATE_REFERENCE[(rank, "outputs")], variants=result), stream)
    return live


""" + anchor)
    anchor = '    step, rank = packet["step"], packet["rank"]\n    with (Path(directory) / f"dictionary-gdn{layer}-state-rank-{rank}-step-{step:03}.json").open("x") as stream:'
    edit(path, anchor, """    if layer == 6 and packet["real_rows"] == 4:
        history = conv[slots[0], :, accepted - 1:accepted + 2].detach().cpu()
        initial = recurrent[slots[accepted - 1]].detach().cpu()
        saved = _GDN6_STATE_REFERENCE.get(packet["rank"])
        if saved is None:
            _GDN6_STATE_REFERENCE[packet["rank"]] = (accepted, history, initial)
        elif (accepted, digest(history), digest(initial)) != (saved[0], digest(saved[1]), digest(saved[2])):
            raise ValueError("block-six repeated solo state input changed")
""" + anchor)
    anchor = "def apply_dictionary_gdn2_history(native, layer, inputs, state, weight, bias, activation, **kwargs):"
    edit(path, anchor, anchor + """
    if layer.prefix.endswith(".layers.6.linear_attn"):
        return replay_dictionary_gdn6_history(native, layer, inputs, state, weight, bias, activation, **kwargs)""")
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "            core_attn_out_spec, last_recurrent_state = (\n                recurrent_update("
    edit(path, anchor, """            if self.prefix.endswith(".layers.6.linear_attn"):
                from functools import partial
                from vllm.v1.worker.gpu.radiance_grouped_observer import replay_dictionary_gdn6_recurrent

                recurrent_update = partial(replay_dictionary_gdn6_recurrent, recurrent_update)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-six-canonical":
    plan = Path(sys.argv[4])
    payloads = {}
    for rank in (0, 1):
        prefix = f"block6-qkvz-rank{rank}"
        manifest, raw = (plan / f"{prefix}.manifest").read_bytes(), (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 6144 * 2:
            raise ValueError("block-six canonical payload outside guard")
        payloads.update({f"{prefix}.manifest": manifest, f"{prefix}.raw": raw,
                         f"{prefix}.seal": hashlib.sha256(manifest).hexdigest().encode()})
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        os.chown(file, *owner)
        records.append(file)
    edit("gate/run_resident_panels.py", '"block5-qkvz-rank1.seal"}:',
         '"block5-qkvz-rank1.seal", ' + ", ".join(map(json.dumps, payloads)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def apply_dictionary_gdn5_qkvz(")
    stop = source.index("\n\ndef ", start + 1)
    block = source[start:stop]
    updated = (block.replace("def apply_dictionary_gdn5_qkvz(inputs, weight, stock):",
                             "def apply_dictionary_gdn5_qkvz(inputs, weight, stock, *, layer=5):")
               .replace('f"block5-qkvz-rank{rank}"', 'f"block{layer}-qkvz-rank{rank}"')
               .replace('f"dictionary-gdn5-qkvz-apply-rank-{rank}', 'f"dictionary-gdn{layer}-qkvz-apply-rank-{rank}')
               .replace('    weight_key = (', '    key = (layer, rank)\n    weight_key = (')
               .replace('if rank not in _DICTIONARY_GDN5_AUTHENTICATED_WEIGHT',
                        'if key not in _DICTIONARY_GDN5_AUTHENTICATED_WEIGHT')
               .replace('_DICTIONARY_GDN5_AUTHENTICATED_WEIGHT[rank]',
                        '_DICTIONARY_GDN5_AUTHENTICATED_WEIGHT[key]'))
    edit(path, block, updated)
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 16),
                                   ("qkvz_in", "mixed_qkvz", " " * 12)):
        anchor = f'{indent}capture_dictionary_block6("qkvz", {inputs}, self.in_proj_qkvz.weight, {output})'
        edit(path, anchor, anchor + f"""
{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

{indent}{output} = apply_dictionary_gdn5_qkvz({inputs}, self.in_proj_qkvz.weight, {output}, layer=6)""")
elif sys.argv[3:] == ["--dictionary-block-six-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_block5(kind, inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_BLOCK6_FRAMES = {}


def capture_dictionary_block6(kind, inputs, weight, output):
    shapes = {"qkvz": (2048, 6144), "out": (2048, 2048)}
    _capture_dictionary_projection(kind, inputs, weight, output, shapes[kind], _DICTIONARY_BLOCK6_FRAMES)


""" + anchor)
    edit(path, "def capture_dictionary_gdn5_read(metadata, conv, recurrent):",
         "def capture_dictionary_gdn5_read(metadata, conv, recurrent, *, layer=5):")
    edit(path, 'f"dictionary-gdn5-state-rank-{rank}-step-{step:03}.json"',
         'f"dictionary-gdn{layer}-state-rank-{rank}-step-{step:03}.json"')
    anchor = '        _drain_successor_projection_frames(\n            root, "heldout-block5", _DICTIONARY_BLOCK5_FRAMES,'
    edit(path, anchor, """        _drain_successor_projection_frames(
            root, "heldout-block6", _DICTIONARY_BLOCK6_FRAMES,
            {f"{kind}-{step:03}" for kind in ("qkvz", "out") for step in _DICTIONARY_PLACEMENTS},
        )
""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 12),
                                   ("qkvz_in", "mixed_qkvz", " " * 8)):
        anchor = f'{indent}if self.prefix.endswith(".layers.5.linear_attn"):\n{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block5'
        edit(path, anchor, f"""{indent}if self.prefix.endswith(".layers.6.linear_attn"):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block6

{indent}    capture_dictionary_block6("qkvz", {inputs}, self.in_proj_qkvz.weight, {output})
""" + anchor)
    anchor = "        # 1.1: Process the multi-query part"
    edit(path, anchor, """        if self.prefix.endswith(".layers.6.linear_attn") and trace_pure_spec:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn5_read

            capture_dictionary_gdn5_read(attn_metadata, conv_state, ssm_state, layer=6)

""" + anchor)
    anchor = '            observe_target_layer("gdn6.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block6

            capture_dictionary_block6("out", input_parallel, self.weight, output_parallel)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-five-canonical":
    plan = Path(sys.argv[4])
    payloads = {}
    for rank in (0, 1):
        prefix = f"block5-qkvz-rank{rank}"
        manifest = (plan / f"{prefix}.manifest").read_bytes()
        raw = (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 4 * 6144 * 2:
            raise ValueError("block-five canonical payload outside guard")
        payloads.update({f"{prefix}.manifest": manifest, f"{prefix}.raw": raw,
                         f"{prefix}.seal": hashlib.sha256(manifest).hexdigest().encode()})
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        os.chown(file, *owner)
        records.append(file)
    edit("gate/run_resident_panels.py", '"block4-canonical-rank1.seal"}:',
         '"block4-canonical-rank1.seal", ' + ", ".join(map(json.dumps, payloads)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_block5(kind, inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_GDN5_AUTHENTICATED_WEIGHT = {}


def apply_dictionary_gdn5_qkvz(inputs, weight, stock):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if packet is None or not directory:
        return stock
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return stock
    from successor_gdn_staged_holdout import digest
    import torch

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    prefix = root / f"block5-qkvz-rank{rank}"
    manifest = prefix.with_suffix(".manifest").read_bytes()
    if len(manifest) > 4096 or hashlib.sha256(manifest).hexdigest() != prefix.with_suffix(".seal").read_text():
        raise ValueError("block-five canonical plan failed authentication")
    cell = json.loads(manifest)
    if (rank != cell["rank"] or cell["positions"] != [46, 47, 48, 49]
            or packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or _PACKET_ARENA[step, 1, start:stop].tolist() != cell["positions"]
            or inputs.shape != (rows, 2048) or weight.shape != (6144, 2048) or stock.shape != (rows, 6144)
            or any(t.dtype != torch.bfloat16 for t in (inputs, weight, stock))
            or digest(inputs[start:stop]) != cell["input_sha256"]):
        raise ValueError("block-five position, activation or projection geometry changed")
    stock_hash = digest(stock[start:stop])
    if dict(slot=slot, rows=rows, stock_sha256=stock_hash) not in cell["arms"]:
        raise ValueError("block-five stock result does not match its placement")
    weight_key = (weight.data_ptr(), weight.stride(), cell["weight_sha256"])
    if rank not in _DICTIONARY_GDN5_AUTHENTICATED_WEIGHT:
        fingerprint = hashlib.sha256()
        for chunk in weight.split(128):
            fingerprint.update(chunk.detach().cpu().contiguous().view(torch.uint8).numpy())
        if fingerprint.hexdigest() != cell["weight_sha256"]:
            raise ValueError("block-five weight differs from the certified checkpoint")
        _DICTIONARY_GDN5_AUTHENTICATED_WEIGHT[rank] = weight_key
    elif _DICTIONARY_GDN5_AUTHENTICATED_WEIGHT[rank] != weight_key:
        raise ValueError("block-five authenticated weight storage changed")
    raw = prefix.with_suffix(".raw").read_bytes()
    if len(raw) != 4 * 6144 * 2 or hashlib.sha256(raw).hexdigest() != cell["canonical_sha256"]:
        raise ValueError("block-five canonical payload differs from the CPU reference")
    result = stock.clone()
    result[start:stop].copy_(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 6144))
    if (digest(result[:start]) != digest(stock[:start]) or digest(result[stop:]) != digest(stock[stop:])
            or digest(result[start:stop]) != cell["canonical_sha256"]):
        raise ValueError("block-five canonical application lost peer fidelity")
    with (root / f"dictionary-gdn5-qkvz-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                       canonical_sha256=cell["canonical_sha256"], stock_sha256=stock_hash), stream)
    return result


""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (("hidden_states", "projected_states_qkvz", " " * 16),
                                   ("qkvz_in", "mixed_qkvz", " " * 12)):
        anchor = f'{indent}capture_dictionary_block5("qkvz", {inputs}, self.in_proj_qkvz.weight, {output})'
        edit(path, anchor, anchor + f"""
{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn5_qkvz

{indent}{output} = apply_dictionary_gdn5_qkvz({inputs}, self.in_proj_qkvz.weight, {output})""")
elif sys.argv[3:] == ["--dictionary-block-five-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"mlp_hc4.", "successor.layer4."))):',
         '"mlp_hc4.", "successor.layer4.", "layer5.", "gdn5.", "attn_hc5.", "mlp_hc5.", '
         '"successor.layer5.", "layer6.", "gdn6.", "successor.layer6."))):')
    anchor = "def capture_dictionary_block4(kind, inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_BLOCK5_FRAMES = {}


def capture_dictionary_block5(kind, inputs, weight, output):
    shapes = {"qkvz": (2048, 6144), "out": (2048, 2048)}
    _capture_dictionary_projection(kind, inputs, weight, output, shapes[kind], _DICTIONARY_BLOCK5_FRAMES)


def capture_dictionary_gdn5_read(metadata, conv, recurrent):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if not directory or packet is None:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    from successor_gdn_staged_holdout import digest

    indices = metadata.spec_state_indices_tensor
    counts = metadata.num_accepted_tokens
    if (indices is None or indices.shape != (len(packet["owners"]), 4)
            or counts is None or counts.numel() < len(packet["owners"])
            or conv.shape[1:] != (4096, 6) or recurrent.shape[1:] != (16, 128, 128)):
        raise ValueError("unexpected block-five native state descriptor")
    accepted = int(counts[slot].item())
    slots = indices[slot].tolist()
    if not (1 <= accepted <= 4 and 0 < slots[0] < conv.shape[0]
            and 0 < slots[accepted - 1] < recurrent.shape[0]):
        raise ValueError("block-five state read exceeds its native cache")
    step, rank = packet["step"], packet["rank"]
    with (Path(directory) / f"dictionary-gdn5-state-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, accepted=accepted,
                       history_sha256=digest(conv[slots[0], :, accepted - 1:accepted + 2]),
                       recurrent_sha256=digest(recurrent[slots[accepted - 1]])), stream)


""" + anchor)
    anchor = "        drain_dictionary_token45_native(root)"
    edit(path, anchor, anchor + """
        _drain_successor_projection_frames(
            root, "heldout-block5", _DICTIONARY_BLOCK5_FRAMES,
            {f"{kind}-{step:03}" for kind in ("qkvz", "out") for step in _DICTIONARY_PLACEMENTS},
        )""")
    edit("target/hyperconnection.py", 'for layer in (2, 3, 4) for branch in ("attn", "mlp")',
         'for layer in (2, 3, 4, 5) for branch in ("attn", "mlp")')
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent, anchor in (
        ("hidden_states", "projected_states_qkvz", " " * 12, '            if ".layers.4." in "." + self.prefix:'),
        ("qkvz_in", "mixed_qkvz", " " * 8, '        if self.prefix.endswith(".layers.2.linear_attn"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn2_qkvz'),
    ):
        edit(path, anchor, f"""{indent}if self.prefix.endswith(".layers.5.linear_attn"):
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block5

{indent}    capture_dictionary_block5("qkvz", {inputs}, self.in_proj_qkvz.weight, {output})
""" + anchor)
    anchor = "        # 1.1: Process the multi-query part"
    edit(path, anchor, """        if self.prefix.endswith(".layers.5.linear_attn") and trace_pure_spec:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn5_read

            capture_dictionary_gdn5_read(attn_metadata, conv_state, ssm_state)

""" + anchor)
    anchor = '            observe_target_layer("gdn5.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block5

            capture_dictionary_block5("out", input_parallel, self.weight, output_parallel)""")
elif sys.argv[3:] == ["--dictionary-canonical-with-qsa-output"]:
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    start = source.index("def apply_dictionary_qsa3_out(")
    stop = source.index("\n\ndef ", start + 1)
    block = source[start:stop]
    guard = " or dictionary_producer_only_arm(packet, slot)"
    if block.count(guard) != 1:
        raise ValueError("unexpected block-three producer guard in the output projection")
    edit(path, block, block.replace(guard, "", 1))
elif sys.argv[3:] == ["--dictionary-canonical-with-block-two-split"]:
    path = "gate/radiance_grouped_observer.py"
    source = (new / path).read_text()
    for name in ("apply_dictionary_gdn2_history", "apply_dictionary_gdn2_out"):
        start = source.index(f"def {name}(")
        stop = source.index("\n\ndef ", start + 1)
        block = source[start:stop]
        guard = " or dictionary_producer_only_arm(packet, slot)"
        if block.count(guard) != 1:
            raise ValueError(f"unexpected block-two producer guard in {name}")
        edit(path, block, block.replace(guard, "", 1))
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-four-canonical-apply":
    plan = Path(sys.argv[4])
    payloads = {}
    for rank in (0, 1):
        prefix = f"block4-canonical-rank{rank}"
        manifest, raw = (plan / f"{prefix}.json").read_bytes(), (plan / f"{prefix}.raw").read_bytes()
        if len(manifest) > 4096 or len(raw) != 2 * 4096 * 2:
            raise ValueError("block-four canonical input exceeds bounded payload")
        payloads.update({f"{prefix}.manifest": manifest, f"{prefix}.raw": raw,
                         f"{prefix}.seal": hashlib.sha256(manifest).hexdigest().encode()})
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        os.chown(file, *owner)
        records.append(file)
    edit("gate/run_resident_panels.py", '"token44-convolution.seal"}:',
         '"token44-convolution.seal", ' + ", ".join(map(json.dumps, payloads)) + "}:")
    path = "gate/radiance_grouped_observer.py"
    anchor = "def apply_dictionary_gdn4_qkv(inputs, weight, stock):"
    edit(path, anchor, """_DICTIONARY_GDN4_CANONICAL_ARMS = set()
_DICTIONARY_GDN4_CANONICAL_WEIGHT = {}


def apply_dictionary_gdn4_canonical(inputs, weight, stock):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if not directory or packet is None or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE:
        return stock
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = focal["slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    root = Path(directory)
    prefix = root / f"block4-canonical-rank{rank}"
    raw = prefix.with_suffix(".manifest").read_bytes()
    if len(raw) > 4096 or hashlib.sha256(raw).hexdigest() != prefix.with_suffix(".seal").read_text():
        raise ValueError("canonical QKV plan seal changed")
    plan = json.loads(raw)
    if (plan["rank"] != rank or plan["positions"] != [44, 45] or stop - start != 4
            or packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or inputs.shape != (rows, 2048) or weight.shape != (6144, 2048) or stock.shape != (rows, 6144)
            or any(t.dtype != torch.bfloat16 for t in (inputs, weight, stock))):
        raise ValueError("canonical QKV rank, positions or projection geometry changed")
    old = stock[start:start + 2, :4096]
    actual_input, actual_stock = digest(inputs[start:start + 2]), digest(old)
    arms = [item for item in plan["arms"] if (item["slot"], item["rows"]) == (slot, rows)
            and (rank, item["step"]) not in _DICTIONARY_GDN4_CANONICAL_ARMS
            and (item["input_sha256"], item["stock_qkv_sha256"]) == (actual_input, actual_stock)]
    if not arms:
        raise ValueError("canonical QKV did not reproduce an unconsumed frozen placement and operands")
    arm = arms[0]
    weight_key = (weight.data_ptr(), weight.stride(), plan["checkpoint_weight_sha256"])
    if rank not in _DICTIONARY_GDN4_CANONICAL_WEIGHT:
        digester = hashlib.sha256()
        for chunk in weight.split(128):
            digester.update(chunk.detach().cpu().contiguous().view(torch.uint8).numpy())
        if digester.hexdigest() != plan["checkpoint_weight_sha256"]:
            raise ValueError("canonical QKV checkpoint weight mismatch")
        _DICTIONARY_GDN4_CANONICAL_WEIGHT[rank] = weight_key
    elif _DICTIONARY_GDN4_CANONICAL_WEIGHT[rank] != weight_key:
        raise ValueError("canonical QKV changed its authenticated resident weight")
    _DICTIONARY_GDN4_CANONICAL_ARMS.add((rank, arm["step"]))
    payload = prefix.with_suffix(".raw").read_bytes()
    if len(payload) != 2 * 4096 * 2 or hashlib.sha256(payload).hexdigest() != plan["canonical_sha256"]:
        raise ValueError("canonical QKV payload hash changed")
    result = stock.clone()
    result[start:start + 2, :4096].copy_(torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(2, 4096))
    if (digest(result[:start]) != digest(stock[:start])
            or digest(result[start + 2:]) != digest(stock[start + 2:])
            or digest(result[start:start + 2, 4096:]) != digest(stock[start:start + 2, 4096:])
            or digest(result[start:start + 2, :4096]) != plan["canonical_sha256"]):
        raise ValueError("canonical QKV changed untargeted rows or Z")
    with (root / f"dictionary-gdn4-canonical-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, frozen_step=arm["step"], slot=slot, rows=rows, positions=plan["positions"],
                       stock_qkv_sha256=arm["stock_qkv_sha256"], effective_sha256=plan["canonical_sha256"],
                       untouched_rows_and_z_exact=True), stream)
    return result


""" + anchor + """
    if _ACTIVE_PACKET is not None and _ACTIVE_PACKET["step"] in _DICTIONARY_TOKEN45_NATIVE:
        return apply_dictionary_gdn4_canonical(inputs, weight, stock)""")
    edit(path, "    if layer.prefix.endswith(\".layers.4.linear_attn\"):\n        return replay_dictionary_gdn4_conv(native, inputs, state, weight, bias, activation, **kwargs)\n", "")
    edit(path, "    replay = replay_dictionary_gdn4_writer(native, kwargs, packet, slot, start)", "    replay = None")
elif sys.argv[3:] == ["--dictionary-block-four-projection-origin"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_block4(kind, inputs, weight, output):"
    edit(path, anchor, """def capture_dictionary_gdn4_producer_projection(inputs, weight, output):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if packet is None or not directory or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE:
        return
    from successor_gdn_staged_holdout import digest
    import torch

    step, rank, rows = packet["step"], packet["rank"], packet["real_rows"]
    focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = focal["slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    if (torch.cuda.is_current_stream_capturing() or stop - start != 4
            or inputs.shape != (rows, 2048) or output.shape != (rows, 6144)
            or weight.shape != (6144, 2048)
            or any(t.dtype != torch.bfloat16 for t in (inputs, weight, output))):
        raise ValueError("block-four producer projection geometry changed")
    # Save only the two authenticated focal activation rows. The large
    # checkpoint weight is shared and referenced by the frozen manifest.
    frame = dict(input=inputs[start:start + 2].detach().cpu().contiguous())
    with (Path(directory) / f"dictionary-gdn4-projection-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, rows=rows,
                       inputs_stride=inputs.stride(), weight_stride=weight.stride(),
                       output_stride=output.stride(), weight_pointer=weight.data_ptr(),
                       input_hashes=[digest(row) for row in frame["input"]],
                       qkv_hashes=[digest(row[:4096]) for row in output[start:start + 2]]), stream)
    with open(Path(directory) / f"dictionary-gdn4-projection-rank-{rank}-step-{step:03}.pt",
              "xb", opener=_open_private_capture) as stream:
        torch.save(frame, stream)


""" + anchor + """
    if kind == "qkvz":
        capture_dictionary_gdn4_producer_projection(inputs, weight, output)""")
elif sys.argv[3:] == ["--dictionary-block-four-convolution-replay"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_gdn4_conv(metadata, conv, qkv, weights, key_width):"
    edit(path, anchor, """def replay_dictionary_gdn4_conv(native, inputs, state, weight, bias, activation, **kwargs):
    packet = _ACTIVE_PACKET
    if packet is None or packet["real_rows"] != 8 or packet["step"] not in _DICTIONARY_GDN4_CONV:
        return native(inputs, state, weight, bias, activation, **kwargs)
    from successor_gdn_staged_holdout import digest
    import torch

    step, rank = packet["step"], packet["rank"]
    slot, count, start, _, recorded_weight, capture = _DICTIONARY_GDN4_CONV[step]
    solo_slot, solo_count, _, _, solo_weight, solo = _DICTIONARY_GDN4_CONV[min(_DICTIONARY_GDN4_CONV)]
    indices = kwargs["conv_state_indices"]
    if (torch.cuda.is_current_stream_capturing() or inputs.shape != (8, 4096)
            or inputs.stride() not in ((4096, 1), (6144, 1))
            or inputs.dtype != torch.bfloat16 or state.dtype != torch.bfloat16
            or state.shape[1:] != (4096, 6) or state.stride()[1:] not in ((6, 1), (1, 4096))
            or count != solo_count or solo_slot != 0 or "output" not in solo
            or kwargs["max_query_len"] != 4 or kwargs["query_start_loc"][:3].tolist() != packet["query_starts"]
            or indices.numel() != 2 or bias is not None or activation != "silu"
            or digest(weight) != digest(recorded_weight) or digest(weight) != digest(solo_weight)
            or digest(capture["history"]) != digest(solo["history"])):
        raise ValueError("block-four convolution replay descriptor, history or weights changed")
    native_slots = indices.tolist()
    if len(set(native_slots)) != 2 or not all(0 < index < state.shape[0] for index in native_slots):
        raise ValueError("invalid block-four convolution shadow slot mapping")
    span = 1 + sum((n - 1) * stride for n, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    if span != 24576 or 3 * span * state.element_size() > 144 * 1024:
        raise ValueError("block-four convolution compact state exceeds its bound")
    compact = torch.empty_strided((3, 4096, 6), (span, *state.stride()[1:]),
                                  dtype=state.dtype, device=state.device).zero_()
    initial = state.index_select(0, indices.long())
    compact[1:].copy_(initial)
    alternate = torch.empty_strided(inputs.shape, inputs.stride(), dtype=inputs.dtype, device=inputs.device)
    alternate.copy_(inputs)
    shadow = dict(kwargs, conv_state_indices=torch.arange(
        1, 3, dtype=indices.dtype, device=indices.device))
    reference_stock = native(alternate, compact, weight, bias, activation, **shadow).clone()
    stock_writes = digest(compact[1:])
    compact[1:].copy_(initial)
    alternate.copy_(inputs)
    column = (1612, 2710)[rank]
    if (digest(alternate[start, column:column + 1]) == digest(solo["input"][0, column:column + 1])
            or digest(alternate[start + 1, column:column + 1]) != digest(solo["input"][1, column:column + 1])):
        raise ValueError("block-four token-44 projection word witness changed")
    alternate[start, column].copy_(solo["input"][0, column])
    counterfactual = native(alternate, compact, weight, bias, activation, **shadow)
    stock = native(inputs, state, weight, bias, activation, **kwargs)
    peer = (1 - slot) * 4
    if (digest(stock) != digest(reference_stock)
            or digest(state.index_select(0, indices.long())) != stock_writes
            or digest(counterfactual[peer:peer + 4]) != digest(stock[peer:peer + 4])
            or digest(compact[2-slot]) != digest(state[native_slots[1-slot]])
            or digest(counterfactual[start]) != digest(stock[start])):
        raise ValueError("block-four convolution shadow lost stock, peer or token-44 fidelity")
    root = Path(_observer_directory())
    with (root / f"dictionary-gdn4-conv-replay-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(column=column, position=44, shadow_stock_exact=True,
                       peer_and_predecessor_exact=True, stock45_sha256=digest(stock[start + 1]),
                       counterfactual45_sha256=digest(counterfactual[start + 1]),
                       solo45_sha256=digest(solo["output"][1])), stream)
    return stock


""" + anchor)
    anchor = "def apply_dictionary_gdn2_history(native, layer, inputs, state, weight, bias, activation, **kwargs):"
    edit(path, anchor, anchor + """
    if layer.prefix.endswith(".layers.4.linear_attn"):
        return replay_dictionary_gdn4_conv(native, inputs, state, weight, bias, activation, **kwargs)""")
elif sys.argv[3:] == ["--dictionary-block-four-convolution-origin"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_dictionary_gdn4_writer(native, **kwargs):"
    edit(path, anchor, """_DICTIONARY_GDN4_CONV = {}


def capture_dictionary_gdn4_conv(metadata, conv, qkv, weights, key_width):
    global _PROJECTION_REFERENCE_BYTES
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if not directory or packet is None or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE:
        return
    import torch

    step = packet["step"]
    focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = focal["slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    indices, accepted = metadata.spec_state_indices_tensor, metadata.num_accepted_tokens
    if (torch.cuda.is_current_stream_capturing() or step in _DICTIONARY_GDN4_CONV
            or len(_DICTIONARY_GDN4_CONV) >= 4 or stop - start != 4
            or conv.dtype != torch.bfloat16 or conv.shape[1:] != (4096, 6)
            or qkv.dtype != torch.bfloat16 or qkv.shape != (packet["real_rows"], 4096)
            or key_width != 1024 or weights.shape != (4096, 4)
            or indices.shape != (len(packet["owners"]), 4)
            or metadata.spec_query_start_loc[:len(packet["owners"]) + 1].tolist() != packet["query_starts"]):
        raise ValueError("block-four convolution descriptor changed")
    native = int(indices[slot, 0].item())
    count = int(accepted[slot].item())
    if not 1 <= count <= 4 or not 0 < native < conv.shape[0]:
        raise ValueError("block-four convolution state coordinate changed")
    size = (3 + 2 + 2) * 4096 * qkv.element_size()
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError("block-four convolution capture exceeds shared research budget")
    _PROJECTION_REFERENCE_BYTES += size
    _DICTIONARY_GDN4_CONV[step] = (slot, count, start, key_width, weights,
        dict(history=conv[native, :, count - 1:count + 2].detach().clone(),
             input=qkv[start:start + 2].detach().clone()))


def drain_dictionary_gdn4_conv(output):
    packet = _ACTIVE_PACKET
    if packet is None or packet["step"] not in _DICTIONARY_GDN4_CONV:
        return
    import torch
    from successor_gdn_staged_holdout import digest

    step, rank = packet["step"], packet["rank"]
    slot, count, start, key_width, weights, frame = _DICTIONARY_GDN4_CONV[step]
    if output.shape != (packet["real_rows"], 4096) or "output" in frame:
        raise ValueError("block-four convolution output descriptor changed")
    frame["output"] = output[start:start + 2].detach().cpu()
    frame = {name: value.cpu() for name, value in frame.items()}
    path = Path(_observer_directory()) / f"dictionary-gdn4-conv-rank-{rank}-step-{step:03}"
    with open(path.with_suffix(".pt"), "xb", opener=_open_private_capture) as stream:
        torch.save(frame, stream)
    with path.with_suffix(".json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, accepted=count, key_width=key_width,
                       weight_sha256=digest(weights.detach().cpu()),
                       hashes={name: digest(value) for name, value in frame.items()}), stream)


""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "        # 1.1: Process the multi-query part"
    edit(path, anchor, """        if self.prefix.endswith(".layers.4.linear_attn") and trace_pure_spec:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn4_conv

            capture_dictionary_gdn4_conv(attn_metadata, conv_state, mixed_qkv_spec, conv_weights,
                                         self.key_dim // self.tp_size)

""" + anchor)
    anchor = '            observe_target_layer(site_prefix + "conv", mixed_qkv_spec)'
    edit(path, anchor, anchor + """
            if self.prefix.endswith(".layers.4.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import drain_dictionary_gdn4_conv

                drain_dictionary_gdn4_conv(mixed_qkv_spec)""")
elif sys.argv[3:] == ["--dictionary-block-four-recurrent-operand-replay"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_dictionary_gdn4_writer(native, **kwargs):"
    edit(path, anchor, """_DICTIONARY_GDN4_SOLO_WRITER = {}


def replay_dictionary_gdn4_writer(native, kwargs, packet, slot, start):
    from successor_gdn_staged_holdout import digest
    import torch

    rank, rows = packet["rank"], packet["real_rows"]
    name = ("k", "v")[rank]
    operand = kwargs[name]
    state = kwargs["initial_state"]
    indices = kwargs["ssm_state_indices"]
    if rows == 4:
        return None
    reference, reference_state = _DICTIONARY_GDN4_SOLO_WRITER[rank]
    if (rows != 8 or indices.shape != (2, 4) or operand.shape[:2] != (1, rows)
            or reference.shape != operand[0, start + 1].shape
            or operand.dtype != reference.dtype or digest(reference) == digest(operand[0, start + 1])
            or state.stride()[1:] != (16384, 128, 1)):
        raise ValueError("unexpected block-four operand replay descriptor")
    native_slots = indices.reshape(-1).tolist()
    if len(set(native_slots)) != 8 or not all(0 < index < state.shape[0] for index in native_slots):
        raise ValueError("block-four operand replay requires disjoint native slots")
    span = 1 + sum((n - 1) * stride for n, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    if span != 262144 or 9 * span * state.element_size() > 9 * 1024**2:
        raise ValueError("block-four compact allocation exceeds research guard")
    compact = torch.empty_strided((9, *state.shape[1:]), (span, *state.stride()[1:]),
                                  dtype=state.dtype, device=state.device)
    compact[0].zero_()
    for index, native_slot in enumerate(native_slots, 1):
        compact[index].copy_(state[native_slot])
    shadow = dict(kwargs, initial_state=compact, ssm_state_indices=torch.arange(
        1, 9, dtype=indices.dtype, device=indices.device).reshape(2, 4))
    stock, _ = native(**shadow)
    stock_output = digest(stock)
    stock_writes = [digest(frame) for frame in compact[1:]]
    for index, native_slot in enumerate(native_slots, 1):
        compact[index].copy_(state[native_slot])
    alternate = operand.clone(memory_format=torch.preserve_format)
    if alternate.stride() != operand.stride():
        raise ValueError("block-four operand replay changed input layout")
    alternate[0, start + 1].copy_(reference)
    corrected, _ = native(**dict(shadow, **{name: alternate}))
    target = slot * 4 + 2
    peer = (1 - slot) * 4
    corrected_write = digest(compact[target])
    if (not all(digest(compact[index + 1]) == stock_writes[index] for index in range(peer, peer + 4))
            or digest(compact[target - 1]) != stock_writes[target - 2]
            or digest(corrected[0, peer:peer + 4]) != digest(stock[0, peer:peer + 4])
            or digest(corrected[0, start]) != digest(stock[0, start])):
        raise ValueError("block-four operand replay changed peers or predecessor")
    return dict(operand=name, position=45, solo_operand_sha256=digest(reference),
                corrected_write_sha256=corrected_write, solo_write_sha256=reference_state,
                corrected_write_matches_solo=corrected_write == reference_state,
                peer_and_predecessor_exact=True, stock_output=stock_output, stock_writes=stock_writes)


""" + anchor)
    anchor = '    result = native(**kwargs)\n    written = [fingerprints(index) for index in native_indices[:2]]'
    edit(path, anchor, """    replay = replay_dictionary_gdn4_writer(native, kwargs, packet, slot, start)
    result = native(**kwargs)
    written = [fingerprints(index) for index in native_indices[:2]]
    if packet["real_rows"] == 4:
        name = ("k", "v")[rank]
        value = kwargs[name][0, start + 1].detach()
        solo = _DICTIONARY_GDN4_SOLO_WRITER.get(rank)
        if solo is None:
            _DICTIONARY_GDN4_SOLO_WRITER[rank] = (value.clone(), written[1]["full"])
        elif (digest(value), written[1]["full"]) != (digest(solo[0]), solo[1]):
            raise ValueError("block-four operand replay solo repeat differs")
    if replay is not None:
        if (replay.pop("stock_output") != digest(result[0])
                or replay.pop("stock_writes") != [digest(state[index]) for index in indices.reshape(-1).tolist()]):
            raise ValueError("block-four compact replay differs from the native output or writes")
        replay["shadow_stock_exact"] = True
        with (Path(directory) / f"dictionary-gdn4-operand-replay-rank-{rank}-step-{step:03}.json").open("x") as stream:
            json.dump(replay, stream)""")
elif sys.argv[3:] == ["--dictionary-block-four-recurrent-writer"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_gdn4_state(metadata, conv, recurrent):"
    edit(path, anchor, """def observe_dictionary_gdn4_writer(native, **kwargs):
    packet, directory = _ACTIVE_PACKET, _observer_directory()
    if not directory or packet is None or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE:
        return native(**kwargs)
    from successor_gdn_staged_holdout import digest
    import torch

    step = packet["step"]
    focal, _ = _DICTIONARY_TOKEN45_NATIVE[step]
    slot, rank = focal["slot"], packet["rank"]
    start, stop = packet["query_starts"][slot:slot + 2]
    state, indices = kwargs["initial_state"], kwargs["ssm_state_indices"]
    if (torch.cuda.is_current_stream_capturing() or stop - start != 4
            or state.ndim != 4 or state.shape[1:] != (16, 128, 128)
            or state.dtype != torch.float32 or not kwargs["inplace_final_state"]
            or indices.shape != (len(packet["owners"]), 4)
            or kwargs["cu_seqlens"].tolist() != packet["query_starts"]):
        raise ValueError("block-four writer descriptor changed")
    native_indices = indices[slot].tolist()
    accepted = int(kwargs["num_accepted_tokens"][slot].item())
    if (not 1 <= accepted <= 4 or len(set(native_indices)) != 4
            or not all(0 < i < state.shape[0] for i in native_indices)
            or (len(packet["owners"]) == 2 and set(native_indices) & set(indices[1-slot].tolist()))):
        raise ValueError("block-four writer state coordinates changed")

    def fingerprints(index):
        frame = state[index].detach().cpu()
        return dict(full=digest(frame), heads=[digest(head) for head in frame])

    incoming = fingerprints(native_indices[accepted - 1])
    operands = {}
    for name in ("q", "k", "v", "a", "b"):
        value = kwargs[name]
        if name in ("a", "b"):
            value = value.unsqueeze(0)
        if value.shape[:2] != (1, packet["real_rows"]):
            raise ValueError(f"block-four writer operand layout changed: {name}")
        operands[name] = [digest(value[0, row].detach().cpu()) for row in range(start, start + 2)]
    result = native(**kwargs)
    written = [fingerprints(index) for index in native_indices[:2]]
    path = Path(directory) / f"dictionary-gdn4-writer-rank-{rank}-step-{step:03}.json"
    with path.open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, indices=native_indices,
                       incoming_accepted=accepted, incoming=incoming, operands=operands,
                       written=written), stream)
    return result


""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "            core_attn_out_spec, last_recurrent_state = (\n                recurrent_update("
    edit(path, anchor, """            if self.prefix.endswith(".layers.4.linear_attn"):
                from functools import partial
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_gdn4_writer

                recurrent_update = partial(observe_dictionary_gdn4_writer, recurrent_update)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-token44-convolution-apply":
    raw = (Path(sys.argv[4]) / "token44-convolution.json").read_bytes()
    if not 0 < len(raw) <= 4096:
        raise ValueError("unexpected token-44 convolution reference size")
    payloads = {"token44-convolution.manifest": raw,
                "token44-convolution.seal": hashlib.sha256(raw).hexdigest().encode()}
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"gdn2-token45.seal"}:',
         '"gdn2-token45.seal", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def apply_dictionary_gdn2_history(native, layer, inputs, state, weight, bias, activation, **kwargs):"
    edit(path, anchor, """def replay_dictionary_token44_convolution(native, inputs, state, weight, bias, activation, **kwargs):
    packet = _ACTIVE_PACKET
    step = packet["step"]
    meta, recorded = _DICTIONARY_TOKEN45_NATIVE[step]
    slot = meta["slot"]
    if packet["real_rows"] != 8 or not dictionary_producer_only_arm(packet, slot):
        return native(inputs, state, weight, bias, activation, **kwargs)
    from successor_gdn_staged_holdout import digest
    import torch

    root = Path(_observer_directory())
    start, stop = meta["starts"][slot:slot + 2]
    raw = (root / "token44-convolution.manifest").read_bytes()
    if not 0 < len(raw) <= 4096 or hashlib.sha256(raw).hexdigest() != (root / "token44-convolution.seal").read_text():
        raise ValueError("token-44 convolution certificate failed authentication")
    certificate = json.loads(raw)
    cell = certificate["placements"][str(slot)]
    indices = kwargs["conv_state_indices"]
    starts = kwargs["query_start_loc"]
    counts = kwargs["num_accepted_tokens"]
    if (stop-start != 4 or inputs.shape != (8, 4096) or inputs.stride() not in ((4096, 1), (6144, 1))
            or state.shape[1:] != (4096, 6) or state.stride()[1:] not in ((6, 1), (1, 4096))
            or inputs.dtype != torch.bfloat16 or state.dtype != torch.bfloat16 or bias is not None or activation != "silu"
            or indices.numel() != 2 or kwargs["max_query_len"] != 4 or starts[:3].tolist() != meta["starts"]
            or int(counts[slot].item()) != cell["accepted"] or digest(weight) != certificate["weight_sha256"]
            or digest(inputs[start:stop]) != cell["input_sha256"]):
        raise ValueError("token-44 replay descriptor, weights or current inputs changed")
    native_slots = indices.tolist()
    if len(set(native_slots)) != 2 or not all(0 < index < state.shape[0] for index in native_slots):
        raise ValueError("invalid token-44 native slot mapping")
    offset = cell["accepted"] - 1
    if digest(state[native_slots[slot], :, offset:offset + 3]) != cell["history_sha256"]:
        raise ValueError("token-44 consumed native history changed")
    span = 1 + sum((n - 1) * stride for n, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    if span != 24576 or 3 * span * state.element_size() > 144 * 1024:
        raise ValueError("token-44 compact native state exceeds its bound")
    shadow = torch.empty_strided((3, 4096, 6), (span, *state.stride()[1:]), dtype=state.dtype,
                                 device=state.device).zero_()
    initial = state.index_select(0, indices.long())
    shadow[1:].copy_(initial)
    shadow_input = torch.empty_strided(inputs.shape, inputs.stride(), dtype=inputs.dtype, device=inputs.device)
    shadow_input.copy_(inputs)
    shadow_kwargs = dict(kwargs, conv_state_indices=torch.arange(1, 3, dtype=indices.dtype, device=indices.device))
    shadow_stock = native(shadow_input, shadow, weight, bias, activation, **shadow_kwargs).clone()
    shadow_written = digest(shadow[1:])
    shadow[1:].copy_(initial)
    shadow_input.copy_(inputs)
    columns = cell["columns"]
    if len(columns) != 2 or sorted(set(columns)) != columns or not all(0 <= c < 4096 for c in columns):
        raise ValueError("invalid token-44 two-word mask")
    for column, word in zip(columns, cell["words"], strict=True):
        shadow_input.view(torch.int16)[start, column] = word if word < 32768 else word - 65536
    if digest(shadow_input[start]) != cell["solo44_input_sha256"]:
        raise ValueError("token-44 substitution did not reproduce the solo operand")
    counterfactual = native(shadow_input, shadow, weight, bias, activation, **shadow_kwargs)
    stock = native(inputs, state, weight, bias, activation, **kwargs)
    if (digest(stock) != digest(shadow_stock) or digest(state.index_select(0, indices.long())) != shadow_written
            or digest(stock[start:stop]) != cell["output_sha256"]
            or digest(counterfactual[:start]) != digest(stock[:start])
            or digest(counterfactual[stop:]) != digest(stock[stop:])):
        raise ValueError("token-44 compact stock shadow failed native output, state or peer fidelity")
    # The tested consumer is token 45. Keep all other live output rows
    # and every production convolution-state write exactly as stock.
    result = stock.clone()
    result[start + 1].copy_(counterfactual[start + 1])
    with (root / f"dictionary-token44-convolution-apply-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, columns=columns, shadow_stock_exact=True, native_write_exact=True,
                       peer_rows_exact=True, output_position=45,
                       counterfactual44_matches_solo=digest(counterfactual[start]) == cell["solo44_output_sha256"],
                       counterfactual45_matches_solo=digest(result[start + 1]) == cell["solo45_output_sha256"],
                       stock45_sha256=digest(stock[start + 1]), effective45_sha256=digest(result[start + 1])), stream)
    return result


""" + anchor)
    source = (new / path).read_text()
    start = source.index(anchor)
    end = source.index("\n\ndef ", start + 1)
    block = source[start:end]
    key = '    root = Path(directory)\n    slot = _heldout_event_slot(root, packet)'
    if block.count(key) != 1:
        raise ValueError("unexpected token-44 convolution anchor")
    edit(path, block, block.replace(key, """    if packet["step"] in _DICTIONARY_TOKEN45_NATIVE:
        return replay_dictionary_token44_convolution(native, inputs, state, weight, bias, activation, **kwargs)
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)""", 1))
elif sys.argv[3:] == ["--dictionary-token45-native-state"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def apply_dictionary_token45_producer(inputs, weight, stock):"
    edit(path, anchor, """_DICTIONARY_TOKEN45_NATIVE = {}


def capture_dictionary_token45_native(metadata, conv, recurrent, qkv, weights):
    global _PROJECTION_REFERENCE_BYTES
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None:
        return
    rows, step = packet["real_rows"], packet["step"]
    if rows not in (4, 8) or packet["graph_mode"] != "NONE":
        return
    import torch

    if torch.cuda.is_current_stream_capturing():
        return
    positions = _PACKET_ARENA[step, 1, :rows].tolist()
    starts = packet["query_starts"]
    slots = [slot for slot, (a, b) in enumerate(zip(starts, starts[1:]))
             if positions[a:b] == [44, 45, 46, 47]]
    if not slots:
        return
    slot, = slots
    start, stop = starts[slot:slot + 2]
    owners = len(packet["owners"])
    indices, accepted = metadata.spec_state_indices_tensor, metadata.num_accepted_tokens
    if (metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes != owners
            or indices is None or indices.shape != (owners, 4) or accepted is None or accepted.numel() < owners
            or conv.shape[1:] != (4096, 6) or recurrent.shape[1:] != (16, 128, 128)
            or conv.dtype != torch.bfloat16 or recurrent.dtype != torch.float32
            or qkv.shape != (rows, 4096) or qkv.dtype != torch.bfloat16 or weights.shape != (4096, 4)
            or step in _DICTIONARY_TOKEN45_NATIVE or len(_DICTIONARY_TOKEN45_NATIVE) >= 4):
        raise ValueError("token-45 producer native state descriptor changed")
    tensor_bytes = sum(t.numel() * t.element_size() for t in (conv[0], qkv[start:stop], weights))
    tensor_bytes += qkv[start:stop].numel() * qkv.element_size()
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + tensor_bytes > 16 * 1024**2:
        raise ValueError("token-45 producer capture exceeds shared 16 MiB budget")
    _PROJECTION_REFERENCE_BYTES += tensor_bytes
    from successor_gdn_staged_holdout import digest

    native = indices[slot].tolist()
    count = int(accepted[slot].item())
    actual_starts = metadata.spec_query_start_loc[:owners + 1].tolist()
    if (not 1 <= count <= 4 or actual_starts != starts or not 0 < native[0] < conv.shape[0]
            or not 0 < native[count - 1] < recurrent.shape[0]):
        raise ValueError("token-45 producer native read lies outside its owner or cache bounds")
    state = recurrent[native[count - 1]].detach().cpu()
    recurrent_heads = [digest(head) for head in state]
    _DICTIONARY_TOKEN45_NATIVE[step] = (
        dict(rank=packet["rank"], step=step, slot=slot, rows=rows, indices=native,
             accepted=count, starts=actual_starts, recurrent_sha256=digest(state), recurrent_heads=recurrent_heads),
        dict(history=conv[native[0]].detach().clone(), input=qkv[start:stop].detach().clone(),
             weight=weights.detach().clone()),
    )


def capture_dictionary_token45_native_output(tensor):
    packet = _ACTIVE_PACKET
    if packet is None or packet["step"] not in _DICTIONARY_TOKEN45_NATIVE:
        return
    meta, values = _DICTIONARY_TOKEN45_NATIVE[packet["step"]]
    start, stop = meta["starts"][meta["slot"]:meta["slot"] + 2]
    if tensor.shape != (meta["rows"], 4096) or "output" in values:
        raise ValueError("token-45 producer native convolution output descriptor changed")
    values["output"] = tensor[start:stop].detach().clone()


def drain_dictionary_token45_native(root):
    import torch
    from successor_gdn_staged_holdout import digest

    if len(_DICTIONARY_TOKEN45_NATIVE) != 4:
        raise ValueError("token-45 producer capture missed a natural four-row span")
    for step, (meta, values) in _DICTIONARY_TOKEN45_NATIVE.items():
        if set(values) != {"history", "input", "weight", "output"}:
            raise ValueError("token-45 producer capture missed native convolution output")
        frame = {k: v.cpu() for k, v in values.items()}
        meta["hashes"] = {k: digest(v) for k, v in frame.items()}
        offset = meta["accepted"] - 1
        meta["consumed_history_sha256"] = digest(frame["history"][:, offset:offset + 3])
        name = root / f"dictionary-token45-native-rank-{meta['rank']}-step-{step:03}"
        with name.with_suffix(".json").open("x") as stream:
            json.dump(meta, stream)
        with open(name.with_suffix(".pt"), "xb", opener=_open_private_capture) as stream:
            torch.save(frame, stream)


""" + anchor)
    edit(path, "        drain_dictionary_token45_operands(root)",
         "        drain_dictionary_token45_operands(root)\n        drain_dictionary_token45_native(root)")
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "        # 1.1: Process the multi-query part"
    edit(path, anchor, """        if self.prefix.endswith(".layers.2.linear_attn") and trace_pure_spec:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_token45_native

            capture_dictionary_token45_native(attn_metadata, conv_state, ssm_state, mixed_qkv_spec, conv_weights)

""" + anchor)
    anchor = '            observe_target_layer(site_prefix + "conv", mixed_qkv_spec)'
    edit(path, anchor, anchor + """
            if self.prefix.endswith(".layers.2.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_token45_native_output

                capture_dictionary_token45_native_output(mixed_qkv_spec)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-token45-producer-apply":
    raw = (Path(sys.argv[4]) / "gdn2-token45-reference.json").read_bytes()
    if not 0 < len(raw) <= 8192:
        raise ValueError("invalid token-45 producer certificate size")
    payloads = {"gdn2-token45.manifest": raw, "gdn2-token45.seal": hashlib.sha256(raw).hexdigest().encode()}
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"gdn4-qkv-rank-1.raw"}:',
         '"gdn4-qkv-rank-1.raw", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def apply_dictionary_gdn2_qkv(inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_TOKEN45_PATCHED_OWNERS = set()


def dictionary_producer_only_arm(packet, slot):
    return packet["owners"][slot] in _DICTIONARY_TOKEN45_PATCHED_OWNERS


def apply_dictionary_token45_producer(inputs, weight, stock):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["real_rows"] != 8 or packet["graph_mode"] != "NONE":
        return stock
    root = Path(directory)
    from successor_gdn_staged_holdout import digest
    import torch

    raw = (root / "gdn2-token45.manifest").read_bytes()
    if not 0 < len(raw) <= 8192 or hashlib.sha256(raw).hexdigest() != (root / "gdn2-token45.seal").read_text():
        raise ValueError("token-45 producer manifest failed authentication")
    cell = json.loads(raw)
    step, rank = packet["step"], packet["rank"]
    # Match the entire natural producer packet, including the other owner.
    found = [v for v in cell["variants"] if all(packet[key] == v[key]
             for key in ("graph_mode", "query_starts", "real_rows", "proposal_hmac"))]
    if not found:
        return stock
    ids, positions = _PACKET_ARENA[step, :2, :8].tolist()
    starts = packet["query_starts"]
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    whole = [_token_hmac(key, ids[a:b]) for a, b in zip(starts, starts[1:])]
    seeds = [_token_hmac(key, ids[a:a+1]) for a in starts[:-1]]
    found = [v for v in found if (positions, whole, seeds) == (v["positions"], v["input_hmac"], v["seed_hmac"])]
    if not found:
        return stock
    variant, = found
    row, slot = variant["row"], variant["slot"]
    owner = packet["owners"][slot]
    if (not starts[slot] <= row < starts[slot + 1] or positions[row] != 45
            or owner in _DICTIONARY_TOKEN45_PATCHED_OWNERS or len(_DICTIONARY_TOKEN45_PATCHED_OWNERS) >= 2):
        raise ValueError("token-45 producer intervention changed ownership or repeated an arm")
    _DICTIONARY_TOKEN45_PATCHED_OWNERS.add(owner)
    if rank != 1:
        return stock
    index = variant["index"]
    if (inputs.shape != (8, 2048) or stock.shape != (8, 6144) or weight.shape != (6144, 2048)
            or not 0 <= index < 4096 or any(t.dtype != torch.bfloat16 for t in (inputs, weight, stock))
            or digest(inputs[row]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(stock[row]) != variant["stock_sha256"]):
        raise ValueError("token-45 producer materialized operands or stock result changed")
    effective = stock.clone()
    word = variant["word"]
    effective.view(torch.int16)[row, index] = word if word < 32768 else word - 65536
    if (digest(effective[row]) != variant["exact_sha256"]
            or digest(effective[:row]) != digest(stock[:row]) or digest(effective[row+1:]) != digest(stock[row+1:])
            or digest(effective[row, 4096:]) != digest(stock[row, 4096:])):
        raise ValueError("token-45 producer intervention changed unrelated rows or Z")
    with (root / f"dictionary-token45-producer-apply-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, row=row, slot=slot, position=45, index=index,
                       exact_sha256=variant["exact_sha256"], peers_and_z_exact=True), stream)
    return effective


""" + anchor)
    # This diagnostic arm measures descendants of the changed producer.
    # It does not apply references sealed against the old descendant state.
    downstream = ("apply_dictionary_gdn2_out", "apply_dictionary_gdn2_history",
                  "apply_dictionary_gdn2_recurrent", "apply_dictionary_qsa3_value",
                  "apply_dictionary_qsa3_token45", "apply_dictionary_qsa3_out", "apply_dictionary_gdn4_qkv")
    for name in downstream:
        source = (new / path).read_text()
        start = source.index(f"def {name}(")
        stop = source.index("\n\ndef ", start)
        function = source[start:stop]
        anchor = "    if slot is None"
        if function.count(anchor) != 1:
            raise ValueError(f"unexpected producer-only guard anchor for {name}")
        edit(path, function, function.replace(anchor,
             "    if slot is None or dictionary_producer_only_arm(packet, slot)", 1))
    path = "target/qwen_gdn_linear_attn.py"
    for a, h, z in ((16, "hidden_states", "projected_states_qkvz"), (12, "qkvz_in", "mixed_qkvz")):
        indent = " " * a
        anchor = f'{indent}{z} = apply_dictionary_gdn2_qkv({h}, self.in_proj_qkvz.weight, {z})'
        edit(path, anchor, anchor + f"""
{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_token45_producer

{indent}{z} = apply_dictionary_token45_producer({h}, self.in_proj_qkvz.weight, {z})""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-four-qkv-state":
    plan = Path(sys.argv[4])
    raw_manifest = (plan / "gdn4-qkv-reference.json").read_bytes()
    if not 0 < len(raw_manifest) <= 8192:
        raise ValueError("invalid block-four QKV manifest size")
    cells = json.loads(raw_manifest)
    payloads = {"gdn4-qkv.manifest": raw_manifest, "gdn4-qkv.seal": hashlib.sha256(raw_manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"gdn4-qkv-rank-{rank}.raw"
        raw = (plan / name).read_bytes()
        if len(raw) != 4 * 4096 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["qkv_sha256"]:
            raise ValueError("block-four reference payload did not match its certificate")
        payloads[name] = raw
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"qsa3-out-rank1.raw"}:',
         '"qsa3-out-rank1.raw", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_block4(kind, inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_BLOCK4_STATE = {}


def apply_dictionary_gdn4_qkv(inputs, weight, stock):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None:
        return stock
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return stock
    import torch
    from successor_gdn_staged_holdout import digest

    step, rows, rank = packet["step"], packet["real_rows"], packet["rank"]
    start, stop = packet["query_starts"][slot:slot + 2]
    raw = (root / "gdn4-qkv.manifest").read_bytes()
    if not 0 < len(raw) <= 8192 or hashlib.sha256(raw).hexdigest() != (root / "gdn4-qkv.seal").read_text():
        raise ValueError("block-four QKV manifest failed authentication")
    cell = json.loads(raw)[str(rank)]
    if (stop - start != 4 or inputs.shape != (rows, 2048) or stock.shape != (rows, 6144)
            or weight.shape != (6144, 2048) or any(t.dtype != torch.bfloat16 for t in (inputs, stock, weight))
            or digest(inputs[start:stop]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(stock[start:stop]) != cell["stock_by_step"][str(_dictionary_reference_step(step))]):
        raise ValueError("block-four QKV materialized operands or stock result changed")
    payload = (root / f"gdn4-qkv-rank-{rank}.raw").read_bytes()
    if len(payload) != 4 * 4096 * 2 or hashlib.sha256(payload).hexdigest() != cell["qkv_sha256"]:
        raise ValueError("block-four QKV reference rows failed authentication")
    effective = stock.clone()
    effective[start:stop, :4096].copy_(torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(4, 4096))
    if (digest(effective[:start]) != digest(stock[:start]) or digest(effective[stop:]) != digest(stock[stop:])
            or digest(effective[start:stop, 4096:]) != digest(stock[start:stop, 4096:])
            or digest(effective[start:stop, :4096]) != cell["qkv_sha256"]):
        raise ValueError("block-four QKV substitution changed peers or Z")
    observe_target_layer("gdn4.qkvz_effective", effective)
    with (root / f"dictionary-gdn4-qkv-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, rows=rows, qkv_sha256=cell["qkv_sha256"], z_and_peers_exact=True), stream)
    return effective


def capture_dictionary_gdn4_state(metadata, conv, recurrent):
    global _PROJECTION_REFERENCE_BYTES
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    step = packet["step"]
    owners = len(packet["owners"])
    indices = metadata.spec_state_indices_tensor
    counts = metadata.num_accepted_tokens
    if (metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes != owners
            or indices is None or indices.shape != (owners, 4) or counts is None or counts.numel() < owners
            or conv.shape[1:] != (4096, 6) or recurrent.shape[1:] != (16, 128, 128)
            or conv.dtype != torch.bfloat16 or recurrent.dtype != torch.float32
            or step in _DICTIONARY_BLOCK4_STATE or len(_DICTIONARY_BLOCK4_STATE) >= 4):
        raise ValueError("unexpected block-four native state descriptor")
    size = sum(t[0].numel() * t.element_size() for t in (conv, recurrent))
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError("block-four state capture exceeds shared research budget")
    _PROJECTION_REFERENCE_BYTES += size
    native = indices[slot].detach().clone()
    count = counts[slot].detach().clone()
    selected = native.gather(0, (count.long().reshape(1) - 1).clamp(0, 3)).long()
    history = torch.index_select(conv, 0, native[:1].long().clamp(0, conv.shape[0] - 1))[0]
    state = torch.index_select(recurrent, 0, selected.clamp(0, recurrent.shape[0] - 1))[0]
    _DICTIONARY_BLOCK4_STATE[step] = (slot, native, count, history, state, conv.shape[0], recurrent.shape[0])


def drain_dictionary_gdn4_state(root):
    import torch
    from successor_gdn_staged_holdout import digest

    if _DICTIONARY_BLOCK4_STATE.keys() != _DICTIONARY_PLACEMENTS.keys():
        raise ValueError("missing block-four native state captures")
    rank = next(iter(_DICTIONARY_PLACEMENTS.values()))["rank"]
    for step, (slot, native, accepted, conv, recurrent, conv_cap, rec_cap) in _DICTIONARY_BLOCK4_STATE.items():
        count, indices = int(accepted.cpu()), native.cpu().tolist()
        if (not 1 <= count <= 4 or not 0 < indices[0] < conv_cap
                or not 0 < indices[count - 1] < rec_cap):
            raise ValueError("block-four state index was outside its native cache")
        raw_history = conv.cpu()
        raw_state = recurrent.cpu()
        name = root / f"dictionary-gdn4-state-rank-{rank}-step-{step:03}"
        with name.with_suffix(".json").open("x") as stream:
            json.dump(dict(rank=rank, step=step, slot=slot, accepted=count, indices=indices,
                           history_sha256=digest(raw_history[:, count - 1:count + 2]),
                           recurrent_sha256=digest(raw_state), full_history_sha256=digest(raw_history)), stream)
        with open(name.with_suffix(".pt"), "xb", opener=_open_private_capture) as stream:
            torch.save(dict(history=raw_history, recurrent=raw_state), stream)


""" + anchor)
    edit(path, '        drain_dictionary_token45_operands(root)',
         '        drain_dictionary_token45_operands(root)\n        drain_dictionary_gdn4_state(root)')
    path = "target/qwen_gdn_linear_attn.py"
    for a, h, z in ((16, "hidden_states", "projected_states_qkvz"), (12, "qkvz_in", "mixed_qkvz")):
        indent = " " * a
        anchor = f'{indent}capture_dictionary_block4("qkvz", {h}, self.in_proj_qkvz.weight, {z})'
        edit(path, anchor, anchor + f"""
{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn4_qkv

{indent}{z} = apply_dictionary_gdn4_qkv({h}, self.in_proj_qkvz.weight, {z})""")
    anchor = "        observe_gdn_entry(self, attn_metadata, conv_state, ssm_state)"
    edit(path, anchor, anchor + """
        if self.prefix.endswith(".layers.4.linear_attn"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn4_state

            capture_dictionary_gdn4_state(attn_metadata, conv_state, ssm_state)""")
elif sys.argv[3:] == ["--dictionary-block-four-projections"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '    "layer2.input", "layer2.prior_block", "layer2.attention_input", "layer2.attention_result",'
    edit(path, anchor, anchor + """
    "gdn0.producer_qkvz_input", "gdn.producer_qkvz_input", "gdn.qkvz_stock", "gdn.ba_raw",
    "gdn.qkv", "gdn.conv", "gdn.recurrent", "gdn.normalized", "gdn.out_local", "gdn.out_reduced",
    "mlp_hc2.norm", "mlp_hc2.down_packed", "mlp_hc2.up", "layer2.mlp_input", "layer2.mlp_result",""")
    anchor = "def drain_dictionary_token45_operands(root):"
    edit(path, anchor, """_DICTIONARY_BLOCK4_FRAMES = {}


def capture_dictionary_block4(kind, inputs, weight, output):
    dimensions = {"qkvz": (2048, 6144), "out": (2048, 2048)}
    _capture_dictionary_projection(kind, inputs, weight, output, dimensions[kind], _DICTIONARY_BLOCK4_FRAMES)


""" + anchor)
    anchor = '        drain_dictionary_token45_operands(root)'
    edit(path, anchor, anchor + """
        _drain_successor_projection_frames(
            root, "heldout-block4", _DICTIONARY_BLOCK4_FRAMES,
            {f"{kind}-{step:03}" for kind in ("qkvz", "out") for step in _DICTIONARY_PLACEMENTS},
        )""")
    anchor = "    report = {step: {site: {row: digest(value) for row, value in records} for site, records in stages.items()}"
    edit(path, anchor, """    import torch

    names = {"gdn0.producer_qkvz_input", "gdn0.qkvz_raw", "gdn0.ba_raw",
             "gdn.producer_qkvz_input", "gdn.qkvz_stock", "gdn.ba_raw"}
    for step, stages in _DICTIONARY_TOKEN45_OPERANDS.items():
        frames = {site: {row: tensor.cpu() for row, tensor in stages[site]}
                  for site in names & stages.keys()}
        if frames:
            name = root / f"dictionary-token45-projections-rank-{rank}-step-{step:03}.pt"
            with open(name, "xb", opener=_open_private_capture) as stream:
                torch.save(frames, stream)
""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    for a, h, z, b in (
        (16, "hidden_states", "projected_states_qkvz", "projected_states_ba"),
        (12, "qkvz_in", "mixed_qkvz", "ba"),
    ):
        indent = " " * a
        anchor = f'{indent}observe_target_layer("gdn0.qkvz_raw", {z})'
        edit(path, anchor, f'{indent}observe_target_layer("gdn0.producer_qkvz_input", {h})\n' + anchor)
        anchor = f'{indent}capture_dictionary_gdn2_qkvz({h}, self.in_proj_qkvz.weight, {z})'
        edit(path, anchor, f"{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n"
             f'{indent}observe_target_layer("gdn.producer_qkvz_input", {h})\n'
             f'{indent}observe_target_layer("gdn.ba_raw", {b})\n' + anchor)
        anchor = f'{indent}observe_target_layer("gdn4.qkvz_raw", {z})'
        edit(path, anchor, anchor + f"""
{indent}from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block4

{indent}capture_dictionary_block4("qkvz", {h}, self.in_proj_qkvz.weight, {z})""")
    anchor = '            observe_target_layer("gdn4.out_local", output_parallel)'
    edit("target/linear.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block4

            observe_target_layer("gdn4.out_input", input_parallel)
            capture_dictionary_block4("out", input_parallel, self.weight, output_parallel)""")
elif sys.argv[3:] == ["--dictionary-block-four-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, '"attn_hc3.", "mlp_hc3.", "qsa."))',
         '"attn_hc3.", "mlp_hc3.", "qsa.", "layer4.", "gdn4.", "attn_hc4.", "mlp_hc4.", "successor.layer4."))')
    anchor = '    "attn_hc3.up", "layer3.attention_input", "qsa.input", "qsa.raw-qkv",'
    edit(path, anchor, anchor + """
    *(f"producer.exit.{layer:02d}.{kind}" for layer in (0, 1, 2) for kind in ("residual", "block", "injection")),
    "gdn0.qkvz_raw", "gdn0.ba_raw", "gdn0.qkv", "gdn0.conv", "gdn0.recurrent", "gdn0.normalized",
    "layer1.carried_block", "layer1.attention_input", "layer1.attention_result",
    "layer2.input", "layer2.prior_block", "layer2.attention_input", "layer2.attention_result",""")
    path = "target/qwen4-model.py"
    anchor = "            if captures_decoder_exit(layer_idx):"
    edit(path, anchor, """            if layer_idx in (0, 1, 2):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_dictionary_token45_operand

                for name, tensor in (
                    ("residual", hidden_states), ("block", block_output), ("injection", injection)
                ):
                    observe_dictionary_token45_operand(f"producer.exit.{layer_idx:02d}.{name}", tensor)
""" + anchor)
    path = "target/hyperconnection.py"
    edit(path, 'for layer in (2, 3) for branch in ("attn", "mlp")',
         'for layer in (2, 3, 4) for branch in ("attn", "mlp")')
    path = "target/qwen_gdn_linear_attn.py"
    anchors = (
        ('                observe_target_layer("gdn4.qkvz_raw", projected_states_qkvz)',
         '                observe_target_layer("gdn4.qkvz_input", hidden_states)'),
        ('            observe_target_layer("gdn0.ba_raw", ba)',
         """        if self.prefix.endswith(".layers.4.linear_attn"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("gdn4.qkvz_input", qkvz_in)
            observe_target_layer("gdn4.qkvz_raw", mixed_qkvz)
            observe_target_layer("gdn4.ba_raw", ba)"""),
    )
    edit(path, anchors[0][0], anchors[0][1] + "\n" + anchors[0][0])
    edit(path, anchors[1][0], anchors[1][0] + "\n" + anchors[1][1])
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-three-output-apply":
    plan = Path(sys.argv[4])
    manifest = (plan / "qsa3-out-reference.json").read_bytes()
    raw = (plan / "qsa3-out-rank1.raw").read_bytes()
    if (not 0 < len(manifest) <= 2048 or len(raw) != 4 * 2048 * 2
            or hashlib.sha256(raw).hexdigest() != json.loads(manifest)["exact_sha256"]):
        raise ValueError("invalid block-three output certificate")
    payloads = {"qsa3-out-reference.manifest": manifest,
                "qsa3-out-reference.seal": hashlib.sha256(manifest).hexdigest().encode(),
                "qsa3-out-rank1.raw": raw}
    for name, payload in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(payload)
        file.chmod(0o600)
        records.append(file)
    allowlist = '"qsa3-token45-rank-1.raw"}:'
    edit("gate/run_resident_panels.py", allowlist,
         '"qsa3-token45-rank-1.raw", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_qsa3_writer(layer, metadata, indexer, qkv):"
    edit(path, anchor, """_DICTIONARY_TOKEN45_OPERANDS = {}
_DICTIONARY_TOKEN45_ROWS = {}
_DICTIONARY_TOKEN45_SITES = {
    "exit.01.block", "exit.02.block", "layer3.input", "successor.layer3.carried_block",
    "successor.layer3.carried_injection", "attn_hc3.residual_in", "attn_hc3.block_in",
    "attn_hc3.residual_out", "attn_hc3.norm", "attn_hc3.down_packed", "attn_hc3.silu",
    "attn_hc3.up", "layer3.attention_input", "qsa.input", "qsa.raw-qkv",
}


def observe_dictionary_token45_operand(site, tensor):
    global _PROJECTION_REFERENCE_BYTES
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if site not in _DICTIONARY_TOKEN45_SITES or not directory or packet is None:
        return
    import torch

    if packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing():
        return
    step, rows = packet["step"], packet["real_rows"]
    if tensor is None or not tensor.ndim or tensor.shape[0] != rows:
        return
    if step not in _DICTIONARY_TOKEN45_ROWS:
        positions = _PACKET_ARENA[step, 1, :rows].tolist()
        _DICTIONARY_TOKEN45_ROWS[step] = tuple(i for i, p in enumerate(positions) if p == 45)
    focus = _DICTIONARY_TOKEN45_ROWS[step]
    if not focus:
        return
    if len(focus) > 2 or (step not in _DICTIONARY_TOKEN45_OPERANDS and len(_DICTIONARY_TOKEN45_OPERANDS) == 24):
        raise ValueError("token-45 writer trace exceeds its scope")
    stage = _DICTIONARY_TOKEN45_OPERANDS.setdefault(step, {})
    if site in stage:
        raise ValueError("token-45 producer boundary recorded twice")
    size = len(focus) * tensor[0].numel() * tensor.element_size()
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError("token-45 writer trace exceeds the shared budget")
    _PROJECTION_REFERENCE_BYTES += size
    stage[site] = [(row, tensor[row].detach().clone()) for row in focus]


def drain_dictionary_token45_operands(root):
    from successor_gdn_staged_holdout import digest

    rank = next(iter(_DICTIONARY_PLACEMENTS.values()))["rank"]
    report = {step: {site: {row: digest(value) for row, value in records} for site, records in stages.items()}
              for step, stages in _DICTIONARY_TOKEN45_OPERANDS.items()}
    with (root / f"dictionary-qsa3-writer-operands-rank-{rank}.json").open("x") as stream:
        json.dump(report, stream)


def apply_dictionary_qsa3_out(inputs, weight, stock):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["rank"] != 1 or packet["real_rows"] != 8:
        return stock
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return stock
    import torch
    from successor_gdn_staged_holdout import digest

    step = packet["step"]
    start, stop = packet["query_starts"][slot:slot+2]
    manifest = (root / "qsa3-out-reference.manifest").read_bytes()
    if len(manifest) > 2048 or hashlib.sha256(manifest).hexdigest() != (root / "qsa3-out-reference.seal").read_text():
        raise ValueError("block-three output manifest failed authentication")
    cell = json.loads(manifest)
    if (stop-start != 4 or inputs.shape != (8, 2048) or stock.shape != (8, 2048)
            or weight.shape != (2048, 2048) or cell["mask"] != [0, 1, 2]
            or any(t.dtype != torch.bfloat16 for t in (inputs, weight, stock))
            or digest(weight) != cell["weight_sha256"] or digest(inputs[start:stop]) != cell["input_sha256"]
            or digest(stock[start:stop]) != cell["stock_sha256"]):
        raise ValueError("block-three output operands or stock result changed")
    raw = (root / "qsa3-out-rank1.raw").read_bytes()
    if len(raw) != 4 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cell["exact_sha256"]:
        raise ValueError("block-three output reference failed authentication")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 2048)
    effective = stock.clone()
    effective[start:start+3].copy_(exact[:3])
    if (digest(effective[:start]) != digest(stock[:start])
            or digest(effective[start+3:]) != digest(stock[start+3:])
            or digest(effective[start:stop]) != cell["exact_sha256"]):
        raise ValueError("block-three output intervention changed a peer or missed its reference")
    with (root / f"dictionary-qsa3-out-apply-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, mask=[0, 1, 2], peers_exact=True,
                       exact_sha256=cell["exact_sha256"]), stream)
    return effective


""" + anchor)
    edit(path, "        drain_dictionary_qsa3_writers(root)",
         "        drain_dictionary_qsa3_writers(root)\n        drain_dictionary_token45_operands(root)")
    anchor = "def observe_target_layer(site, tensor, *, owner_override=None):"
    # Leave the docstring first, then add the independent producer tap before the selected-role filter.
    source = (new / path).read_text()
    i = source.index(anchor)
    body = source.index("    directory = _observer_directory()", i)
    signature = source[i:body + len("    directory = _observer_directory()")]
    edit(path, signature, signature.replace("    directory = _observer_directory()",
                                             "    observe_dictionary_token45_operand(site, tensor)\n"
                                             "    directory = _observer_directory()"))
    anchor = '                capture_dictionary_block3("out", input_parallel, self.weight, output_parallel)'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_qsa3_out

                output_parallel = apply_dictionary_qsa3_out(input_parallel, self.weight, output_parallel)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-three-cache-apply":
    plan = Path(sys.argv[4])
    manifest = (plan / "qsa3-token45-reference.json").read_bytes()
    if not 0 < len(manifest) <= 65536:
        raise ValueError("unexpected token-45 cache certificate size")
    cells = json.loads(manifest)
    payloads = {"qsa3-token45.manifest": manifest,
                "qsa3-token45.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"qsa3-token45-rank-{rank}.raw"
        raw = (plan / name).read_bytes()
        if (not 0 < len(raw) <= 4096 or len(raw) % 2
                or any(hashlib.sha256(part).hexdigest() != cells[str(rank)]["solo"][f"{kind}_sha256"]
                       for kind, part in (("key", raw[:len(raw) // 2]), ("value", raw[len(raw) // 2:])))):
            raise ValueError("invalid token-45 cache payload")
        payloads[name] = raw
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"qsa3-v-reference.seal"}:',
         '"qsa3-v-reference.seal", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    anchor = "def capture_dictionary_qsa3_cache(query, keys, values, logical, table, owners, stock):"
    edit("gate/radiance_grouped_observer.py", anchor, """def apply_dictionary_qsa3_token45(native, query, keys, values, logical, table, owners, stock):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["real_rows"] != 8:
        return
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step = packet["rank"], packet["step"]
    start, stop = packet["query_starts"][slot:slot + 2]
    raw_manifest = (root / "qsa3-token45.manifest").read_bytes()
    if len(raw_manifest) > 65536 or hashlib.sha256(raw_manifest).hexdigest() != (root / "qsa3-token45.seal").read_text():
        raise ValueError("token-45 cache manifest failed authentication")
    cell = json.loads(raw_manifest)[str(rank)]
    expected = cell["captures"][str(_dictionary_reference_step(step))]
    _, bundle = _DICTIONARY_QSA3_CACHE[step]
    if len(bundle) != len(expected) or any(
        entry["logical"] != prior["logical"]
        or {name: digest(data) for name, data in tensors.items()} != prior["hashes"]
        for (entry, tensors), prior in zip(bundle, expected, strict=True)
    ):
        raise ValueError("token-45 shadow changed frozen selection, cache bytes, query or stock output")
    pages, page_size, heads, width = keys.shape
    if (packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing() or stop - start != 4
            or page_size != 2176 or query.shape != stock.shape or query.shape[0] != 8
            or values.shape != keys.shape or keys.element_size() != 1 or table.ndim != 2
            or table.shape[0] < 2 or table.numel() * table.element_size() > 1024**2
            or any(x not in (0, 1) for x in owners.tolist())
            or int(logical.max().item()) >= page_size):
        raise ValueError("token-45 shadow has an unsupported descriptor")
    source = table[:2, 0].long()
    if any(not 0 <= page < pages for page in source.tolist()):
        raise ValueError("token-45 shadow has an invalid owner page")
    # One page per owner prevents a shared physical prefix page from
    # silently changing another owner's attention inputs.
    span_bytes = 2 * page_size * heads * width * (keys.element_size() + values.element_size())
    if not 0 < span_bytes <= 8 * 1024**2:
        raise ValueError("token-45 shadow page allocation exceeds the limit")
    sk = keys.view(torch.uint8).index_select(0, source).view(keys.dtype)
    sv = values.view(torch.uint8).index_select(0, source).view(values.dtype)
    mapping = torch.full_like(table, -1)
    mapping[:2, 0] = torch.arange(2, dtype=table.dtype, device=table.device)
    shadow_stock = torch.empty_like(stock)
    native(query, sk, sv, logical, mapping, owners, shadow_stock)
    if digest(shadow_stock) != digest(stock):
        raise ValueError("compact token-45 stock replay changed native attention")
    raw = (root / f"qsa3-token45-rank-{rank}.raw").read_bytes()
    width_bytes = heads * width
    if len(raw) != 2 * width_bytes:
        raise ValueError("token-45 shadow byte width changed")
    for kind, cache, data in (("key", sk, raw[:width_bytes]), ("value", sv, raw[width_bytes:])):
        if hashlib.sha256(data).hexdigest() != cell["solo"][f"{kind}_sha256"]:
            raise ValueError("token-45 shadow reference bytes failed authentication")
        cache.view(torch.uint8)[slot, 45].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(heads, width))
    corrected = torch.empty_like(stock)
    native(query, sk, sv, logical, mapping, owners, corrected)
    if digest(corrected[:start]) != digest(stock[:start]) or digest(corrected[stop:]) != digest(stock[stop:]):
        raise ValueError("token-45 shadow changed peer output")
    observe_target_layer("qsa.cache-stock-attention", stock.flatten(1))
    stock[start:stop].copy_(corrected[start:stop])
    with (root / f"dictionary-qsa3-token45-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, rank=rank, slot=slot, token=45, shadow_stock_exact=True,
                       peers_exact=True, live_cache_written=False,
                       effective=[digest(row) for row in corrected[start:stop]]), stream)


_DICTIONARY_QSA3_WRITERS = {}


def capture_dictionary_qsa3_writer(layer, metadata, indexer, qkv):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or qkv is None:
        return
    import torch
    from successor_gdn_staged_holdout import digest

    step, rank, rows = (packet[name] for name in ("step", "rank", "real_rows"))
    num_tokens = metadata.num_actual_tokens
    if packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing() or num_tokens != rows:
        return
    positions = _PACKET_ARENA[step, 1, :rows].tolist()
    matches = [i for i, position in enumerate(positions) if position == 45]
    if not matches:
        return
    if len(_DICTIONARY_QSA3_WRITERS) >= 24 or step in _DICTIONARY_QSA3_WRITERS:
        raise ValueError("token-45 producer probe exceeded its capture bound")
    keys, values = layer.kv_cache.transpose(1, 2).split(layer.head_dim, dim=-1)
    pages, size = keys.shape[:2]
    records = []
    starts = packet["query_starts"]
    for row in matches:
        owner = int(indexer.token_to_req[row].item())
        index = int(metadata.slot_mapping[row].item())
        logical = int(indexer.logical_positions[row].item())
        if (logical != 45 or not 0 <= owner < len(starts) - 1 or not starts[owner] <= row < starts[owner + 1]
                or int(metadata.block_table[owner, 0].item()) != index // size
                or index % size != 45 or not 0 <= index < pages * size):
            raise ValueError("token-45 producer does not bind to its owner page")
        physical, offset = divmod(index, size)
        records.append(dict(row=row, owner=owner, logical=logical, physical_page=physical,
                            qkv_sha256=digest(qkv[row]), key_sha256=digest(keys[physical, offset]),
                            value_sha256=digest(values[physical, offset])))
    _DICTIONARY_QSA3_WRITERS[step] = dict(step=step, rank=rank, rows=rows, writers=records)


def drain_dictionary_qsa3_writers(root):
    with (root / f"dictionary-qsa3-writers-rank-{next(iter(_DICTIONARY_PLACEMENTS.values()))['rank']}.json").open("x") as stream:
        json.dump(list(_DICTIONARY_QSA3_WRITERS.values()), stream)


""" + anchor)
    edit("gate/radiance_grouped_observer.py", "        drain_dictionary_qsa3_cache(root)",
         "        drain_dictionary_qsa3_cache(root)\n        drain_dictionary_qsa3_writers(root)")
    path = "target/qsa.py"
    anchor = """            capture_dictionary_qsa3_cache(query[:num_tokens], key_cache, value_cache, logical_indices,
                                          attn_metadata.block_table, token_to_req, output[:num_tokens])"""
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_qsa3_token45

            apply_dictionary_qsa3_token45(qsa_sparse_paged_attention, query[:num_tokens], key_cache, value_cache,
                                         logical_indices, attn_metadata.block_table, token_to_req, output[:num_tokens])""")
    anchor = '            observe_target_layer("qsa.selected", selected)\n            observe_target_layer("qsa.main-query", query)'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa3_writer

            capture_dictionary_qsa3_writer(self, main_metadata, indexer_metadata, qkv)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-three-cache":
    manifest = (Path(sys.argv[4]) / "qsa3-v-reference.json").read_bytes()
    if not 0 < len(manifest) < 2048:
        raise ValueError("unexpected QSA V certificate size")
    for name, payload in (("qsa3-v-reference.manifest", manifest),
                          ("qsa3-v-reference.seal", hashlib.sha256(manifest).hexdigest().encode())):
        file = new / "observer/panel-1" / name
        file.write_bytes(payload)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"gdn2-recurrent.raw"}:',
         '"gdn2-recurrent.raw", "qsa3-v-reference.manifest", "qsa3-v-reference.seal"}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_block3(kind, inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_QSA3_CACHE = {}


def apply_dictionary_qsa3_value(inputs, weight, stock):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["rank"] != 1 or packet["real_rows"] != 8:
        return stock
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return stock
    import torch
    from successor_gdn_staged_holdout import digest

    step = packet["step"]
    start, stop = packet["query_starts"][slot:slot + 2]
    raw = (root / "qsa3-v-reference.manifest").read_bytes()
    if not 0 < len(raw) < 2048 or hashlib.sha256(raw).hexdigest() != (root / "qsa3-v-reference.seal").read_text():
        raise ValueError("QSA V certificate failed authentication")
    cell = json.loads(raw)
    if (stop - start != 4 or inputs.shape != (8, 2048) or weight.shape != (4608, 2048)
            or stock.shape != (8, 4608) or cell["row"] != 2 or not 4352 <= cell["column"] < 4608
            or any(t.dtype != torch.bfloat16 for t in (inputs, weight, stock))
            or digest(inputs[start:stop]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(stock[start:stop]) != cell["stock_sha256"]):
        raise ValueError("QSA V substitution operands or stock result changed")
    effective = stock.clone()
    word = cell["word"]
    effective.view(torch.int16)[start + 2, cell["column"]] = word if word < 32768 else word - 65536
    if (digest(effective[start:stop]) != cell["exact_sha256"]
            or digest(effective[:start]) != digest(stock[:start]) or digest(effective[stop:]) != digest(stock[stop:])):
        raise ValueError("QSA V substitution changed a peer or missed the reference")
    with (root / f"dictionary-qsa3-v-apply-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, position=48, column=cell["column"],
                       exact_sha256=cell["exact_sha256"], peers_exact=True), stream)
    return effective


def capture_dictionary_qsa3_cache(query, keys, values, logical, table, owners, stock):
    global _PROJECTION_REFERENCE_BYTES
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    if (packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or stop - start != 4 or logical.shape[0] != rows or query.shape != stock.shape
            or keys.ndim != 4 or keys.shape != values.shape or keys.element_size() != 1
            or keys.dtype != values.dtype or query.dtype != torch.bfloat16
            or query.shape[0] != rows or keys.shape[-1] != query.shape[-1]
            or step in _DICTIONARY_QSA3_CACHE or len(_DICTIONARY_QSA3_CACHE) == 4):
        raise ValueError("unexpected packed QSA cache capture descriptor")
    pages, page_size, heads, width = keys.shape
    bundle = []
    for focal in range(start, stop):
        owner = int(owners[focal].item())
        if owner != slot or not 0 <= owner < table.shape[0]:
            raise ValueError("QSA cache capture owner disagrees with sealed packet")
        IDs = [i for i in logical[focal].tolist() if i >= 0]
        position = int(_PACKET_ARENA[step, 1, focal].item())
        scheduler_computed_offset = int(packet["computed_tokens_host"][slot]) + focal - start
        if not 0 < len(IDs) <= 64 or len(set(IDs)) != len(IDs) or max(IDs) > position:
            raise ValueError("QSA cache capture selection exceeds the synthetic witness")
        selected = torch.tensor(IDs, dtype=torch.long, device=keys.device)
        page = selected // page_size
        if max(IDs) // page_size >= table.shape[1]:
            raise ValueError("QSA selection exceeds the owner page table")
        physical = table[owner].index_select(0, page).long()
        coords = physical.tolist()
        if any(not 0 <= value < pages for value in coords):
            raise ValueError("QSA consumer selected an invalid physical page")
        offset = selected % page_size
        size = 2 * len(IDs) * heads * width + 2 * query[focal].numel() * query.element_size()
        if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
            raise ValueError("QSA selected K/V capture exceeds shared reference budget")
        _PROJECTION_REFERENCE_BYTES += size
        tensors = dict(query=query[focal].detach().clone(), stock=stock[focal].detach().clone(),
                       key=keys.view(torch.uint8)[physical, offset], value=values.view(torch.uint8)[physical, offset])
        bundle.append((dict(position=position, scheduler_computed_offset=scheduler_computed_offset,
                            owner=owner, logical=IDs, physical_pages=coords),
                       tensors))
    _DICTIONARY_QSA3_CACHE[step] = (
        dict(rank=rank, step=step, slot=slot, rows=rows, page_size=page_size, dtype=str(keys.dtype)), bundle,
    )


def drain_dictionary_qsa3_cache(root):
    import torch
    from successor_gdn_staged_holdout import digest

    if _DICTIONARY_QSA3_CACHE.keys() != _DICTIONARY_PLACEMENTS.keys():
        raise ValueError("missing selected QSA cache read receipts")
    for step, (meta, bundle) in _DICTIONARY_QSA3_CACHE.items():
        record = []
        frames = []
        for item, values in bundle:
            frame = {name: value.cpu() for name, value in values.items()}
            record.append(dict(item, hashes={name: digest(value) for name, value in frame.items()}))
            frames.append(frame)
        name = root / f"dictionary-qsa3-cache-rank-{meta['rank']}-step-{step:03}"
        with name.with_suffix(".json").open("x") as stream:
            json.dump(dict(meta, selected=record), stream)
        with open(name.with_suffix(".pt"), "xb", opener=_open_private_capture) as stream:
            torch.save(frames, stream)


""" + anchor)
    edit(path, '        drain_dictionary_gdn2_recurrent(root)', '        drain_dictionary_gdn2_recurrent(root)\n'
         '        drain_dictionary_qsa3_cache(root)')
    path = "target/qsa.py"
    anchor = '            capture_dictionary_block3("qkv", hidden_states, self.qkv_proj.weight, qkv)'
    edit(path, anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_qsa3_value

            qkv = apply_dictionary_qsa3_value(hidden_states, self.qkv_proj.weight, qkv)""")
    anchor = """            output[:num_tokens],
        )
        return output


class Qwen4ExpQSAAttention"""
    edit(path, anchor, """            output[:num_tokens],
        )
        if ".layers.3." in layer.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_qsa3_cache

            capture_dictionary_qsa3_cache(query[:num_tokens], key_cache, value_cache, logical_indices,
                                          attn_metadata.block_table, token_to_req, output[:num_tokens])
        return output


class Qwen4ExpQSAAttention""")
elif sys.argv[3:] == ["--dictionary-block-three-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '"layer2.", "gdn.", "attn_hc2.", "mlp_hc2."))'
    edit(path, anchor, '"layer2.", "gdn.", "attn_hc2.", "mlp_hc2.", "layer3.", "successor.layer3.", '
         '"attn_hc3.", "mlp_hc3.", "qsa."))')
    anchor = "def capture_dictionary_gdn2_history(metadata, conv):"
    edit(path, anchor, """_DICTIONARY_BLOCK3_FRAMES = {}
_DICTIONARY_BLOCK3_SHAPES = {
    "attn-down": (8192, 272), "mlp-down": (8192, 272), "qkv": (2048, 4608), "out": (2048, 2048),
}


def capture_dictionary_block3(kind, inputs, weight, output):
    _capture_dictionary_projection(kind, inputs, weight, output,
                                   _DICTIONARY_BLOCK3_SHAPES[kind], _DICTIONARY_BLOCK3_FRAMES)


""" + anchor)
    edit(path, "        drain_dictionary_gdn2_recurrent(root)", """        drain_dictionary_gdn2_recurrent(root)
        _drain_successor_projection_frames(
            root, "heldout-block3", _DICTIONARY_BLOCK3_FRAMES,
            {f"{kind}-{step:03}" for kind in _DICTIONARY_BLOCK3_SHAPES for step in _DICTIONARY_PLACEMENTS},
        )""")
    path = "target/hyperconnection.py"
    edit(path, """            (site for branch, site in (("attn", "attn_hc2."), ("mlp", "mlp_hc2."))
             if self.input_mix_weight_up.prefix.endswith(f".layers.2.{branch}_hyper_connection.input_mix_weight_up")),""",
         """            (f"{branch}_hc{layer}." for layer in (2, 3) for branch in ("attn", "mlp")
             if self.input_mix_weight_up.prefix.endswith(
                 f".layers.{layer}.{branch}_hyper_connection.input_mix_weight_up")),""")
    anchor = '                observe_target_layer(block2_site + "down_packed", down_and_injection)'
    edit(path, anchor, anchor + """
                if block2_site in {"attn_hc3.", "mlp_hc3."}:
                    from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block3

                    capture_dictionary_block3(block2_site.split("_")[0] + "-down", xn,
                                              self.input_mix_weight_down_block_inject.weight, down_and_injection)""")
    path = "target/qsa.py"
    anchor = '        observe_qsa("raw-qkv", qkv)'
    edit(path, anchor, anchor + """
        if ".layers.3." in self.layer_name and self.qkv_proj.bias is None:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block3

            capture_dictionary_block3("qkv", hidden_states, self.qkv_proj.weight, qkv)""")
    path = "target/linear.py"
    anchor = '                capture_successor_qsa3(input_parallel, self.weight, output_parallel, kind="out")'
    edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_block3

                observe_target_layer("qsa.local-projection-input", input_parallel)
                capture_dictionary_block3("out", input_parallel, self.weight, output_parallel)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-two-recurrent-apply":
    plan = Path(sys.argv[4])
    manifest = (plan / "recurrent-reference.json").read_bytes()
    raw = (plan / "recurrent-rank0-heads.raw").read_bytes()
    if len(manifest) > 8192 or len(raw) != 2 * 128 * 128 * 4:
        raise ValueError("unexpected recurrent repair payload")
    if hashlib.sha256(raw).hexdigest() != json.loads(manifest)["head_sha256"]:
        raise ValueError("recurrent repair payload failed authentication")
    payloads = {"gdn2-recurrent.manifest": manifest,
                "gdn2-recurrent.seal": hashlib.sha256(manifest).hexdigest().encode(),
                "gdn2-recurrent.raw": raw}
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"gdn2-out-reference.raw"}:',
         '"gdn2-out-reference.raw", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    anchor = "def capture_dictionary_gdn2_recurrent(state, metadata, q, k, v, a, b, decay, bias):"
    edit("gate/radiance_grouped_observer.py", anchor, """def apply_dictionary_gdn2_recurrent(native, **kwargs):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["rank"] != 0 or packet["real_rows"] != 8:
        return native(**kwargs)
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return native(**kwargs)
    import torch
    from successor_gdn_staged_holdout import digest

    step = packet["step"]
    start, stop = packet["query_starts"][slot:slot + 2]
    state = kwargs["initial_state"]
    indices = kwargs["ssm_state_indices"]
    counts = kwargs["num_accepted_tokens"]
    manifest = (root / "gdn2-recurrent.manifest").read_bytes()
    if len(manifest) > 8192 or hashlib.sha256(manifest).hexdigest() != (root / "gdn2-recurrent.seal").read_text():
        raise ValueError("recurrent repair manifest failed authentication")
    cell = json.loads(manifest)
    if (packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or stop - start != 4 or indices.shape != (2, 4) or not kwargs["inplace_final_state"]
            or kwargs["cu_seqlens"].tolist() != packet["query_starts"] or counts[slot].item() != cell["accepted"]
            or state.shape[1:] != (16, 128, 128) or state.stride()[1:] != (16384, 128, 1)
            or state.dtype != torch.float32 or cell["heads"] != [8, 9]):
        raise ValueError("recurrent repair descriptor changed")
    native_slots = indices.reshape(-1).tolist()
    if len(set(native_slots)) != 8 or not all(0 < index < state.shape[0] for index in native_slots):
        raise ValueError("recurrent repair requires disjoint native read/write slots")
    focal = slot * 4 + cell["accepted"] - 1
    if digest(state[native_slots[focal]]) != cell["mixed_state"]:
        raise ValueError("recurrent repair state digest differs from the frozen mixed read")
    operands = {name: kwargs[name][0, start:stop] for name in ("q", "k", "v")}
    operands.update(a=kwargs["a"][start:stop], b=kwargs["b"][start:stop],
                    decay=kwargs["A_log"], bias=kwargs["dt_bias"])
    if {name: digest(value) for name, value in operands.items()} != cell["operands"]:
        raise ValueError("recurrent repair operands differ from the frozen read")
    span = 1 + sum((n - 1) * stride for n, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    if span != 262144 or 9 * span * state.element_size() > 9 * 1024**2:
        raise ValueError("recurrent compact allocation span exceeds the research guard")
    compact = torch.empty_strided((9, *state.shape[1:]), (span, *state.stride()[1:]),
                                  dtype=state.dtype, device=state.device).zero_()
    all_slots = indices.reshape(-1).long()
    initial = state.index_select(0, all_slots)
    compact[1:].copy_(initial)
    shadow = dict(kwargs, initial_state=compact, ssm_state_indices=torch.arange(
        1, 9, device=indices.device, dtype=indices.dtype).reshape(2, 4))
    stock_shadow, _ = native(**shadow)
    stock_shadow_state = digest(compact[1:])
    compact[1:].copy_(initial)
    raw = (root / "gdn2-recurrent.raw").read_bytes()
    if len(raw) != 2 * 128 * 128 * 4 or hashlib.sha256(raw).hexdigest() != cell["head_sha256"]:
        raise ValueError("recurrent repair raw heads failed authentication")
    heads = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(2, 128, 128)
    compact[1 + focal, 8:10].copy_(heads)
    if digest(compact[1 + focal]) != cell["solo_state"]:
        raise ValueError("two-head substitution did not reproduce the exact solo state")
    corrected, _ = native(**shadow)
    stock, live_state = native(**kwargs)
    if (stock.ndim != 4 or stock.shape[:2] != (1, 8) or digest(stock_shadow) != digest(stock)
            or digest(state.index_select(0, all_slots)) != stock_shadow_state
            or [digest(row) for row in stock[0, start:stop]] != cell["stock_recurrent_by_step"][str(_dictionary_reference_step(step))]
            or digest(corrected[:, :start]) != digest(stock[:, :start])
            or digest(corrected[:, stop:]) != digest(stock[:, stop:])):
        raise ValueError("recurrent compact stock fidelity or peer output failed")
    effective = stock.clone()
    effective[:, start:stop].copy_(corrected[:, start:stop])
    with (root / f"dictionary-gdn2-recurrent-apply-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, heads=[8, 9], stock_shadow_exact=True, native_write_exact=True,
                       peer_exact=True, effective=[digest(row) for row in effective[0, start:stop]]), stream)
    return effective, live_state


""" + anchor)
    anchor = "            core_attn_out_spec, last_recurrent_state = (\n                fused_sigmoid_gating_delta_rule_update("
    edit("target/qwen_gdn_linear_attn.py", anchor, """            recurrent_update = fused_sigmoid_gating_delta_rule_update
            if self.prefix.endswith(".layers.2.linear_attn"):
                from functools import partial
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn2_recurrent

                recurrent_update = partial(apply_dictionary_gdn2_recurrent, recurrent_update)
            core_attn_out_spec, last_recurrent_state = (
                recurrent_update(""")
elif sys.argv[3:] == ["--dictionary-block-two-recurrent"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_gdn2_history(metadata, conv):"
    edit(path, anchor, """_DICTIONARY_GDN2_RECURRENT = {}


def capture_dictionary_gdn2_recurrent(state, metadata, q, k, v, a, b, decay, bias):
    global _PROJECTION_REFERENCE_BYTES
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["rank"] != 0:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    step, rows = packet["step"], packet["real_rows"]
    start, stop = packet["query_starts"][slot:slot + 2]
    indices = metadata.spec_state_indices_tensor
    counts = metadata.num_accepted_tokens
    owners = len(packet["owners"])
    if (step in _DICTIONARY_GDN2_RECURRENT or len(_DICTIONARY_GDN2_RECURRENT) == 4
            or metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes != owners
            or indices is None or indices.shape != (owners, 4) or counts is None or counts.numel() < owners
            or state.ndim != 4 or state.dtype != torch.float32 or stop - start != 4
            or any(t.ndim != 4 or t.shape[:2] != (1, rows) for t in (q, k, v))
            or any(t.shape[0] != rows for t in (a, b))):
        raise ValueError("unexpected rank-zero recurrent descriptor")
    operands = dict(q=q[0, start:stop], k=k[0, start:stop], v=v[0, start:stop],
                    a=a[start:stop], b=b[start:stop], decay=decay, bias=bias)
    size = state[0].numel() * state.element_size()
    size += sum(t.numel() * t.element_size() for t in operands.values())
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError("rank-zero recurrent capture exceeds the shared budget")
    _PROJECTION_REFERENCE_BYTES += size
    native = indices[slot].detach().clone()
    accepted = counts[slot].detach().clone()
    column = (accepted.long().reshape(1) - 1).clamp(0, 3)
    selected = native.gather(0, column).long().clamp(0, state.shape[0] - 1)
    initial = torch.index_select(state, 0, selected)[0]
    _DICTIONARY_GDN2_RECURRENT[step] = (
        slot, rows, native, accepted, initial, state.shape[0],
        {name: value.detach().clone() for name, value in operands.items()},
    )


def drain_dictionary_gdn2_recurrent(root):
    import torch
    from successor_gdn_staged_holdout import digest

    if next(iter(_DICTIONARY_PLACEMENTS.values()))["rank"] != 0:
        return
    if _DICTIONARY_GDN2_RECURRENT.keys() != _DICTIONARY_PLACEMENTS.keys():
        raise ValueError("missing rank-zero recurrent frames")
    for step, (slot, rows, native, accepted, state, capacity, operands) in _DICTIONARY_GDN2_RECURRENT.items():
        count, indices = int(accepted.cpu()), native.cpu().tolist()
        if not 1 <= count <= 4 or not all(0 < i < capacity for i in indices):
            raise ValueError("rank-zero recurrent read outside native slot bounds")
        data = dict(step=step, slot=slot, rows=rows, accepted=count,
                    indices=indices, selected=indices[count - 1], capacity=capacity,
                    state_sha256=digest(state), operand_sha256={name: digest(t) for name, t in operands.items()})
        name = root / f"dictionary-gdn2-recurrent-step-{step:03}"
        with name.with_suffix(".json").open("x") as stream:
            json.dump(data, stream)
        with open(name.with_suffix(".pt"), "xb", opener=_open_private_capture) as stream:
            torch.save({"state": state.cpu(), **{name: t.cpu() for name, t in operands.items()}}, stream)


""" + anchor)
    edit(path, "        drain_dictionary_gdn2_split(root)",
         "        drain_dictionary_gdn2_split(root)\n        drain_dictionary_gdn2_recurrent(root)")
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "            core_attn_out_spec, last_recurrent_state = ("
    edit(path, anchor, """            if self.prefix.endswith(".layers.2.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn2_recurrent

                capture_dictionary_gdn2_recurrent(
                    ssm_state, attn_metadata, query_spec, key_spec, value_spec, a_spec, b_spec,
                    self.A_log, self.dt_bias,
                )
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-two-split-apply":
    plan = Path(sys.argv[4])
    manifest = (plan / "gdn2-split-reference.json").read_bytes()
    raw = (plan / "gdn2-out-reference.raw").read_bytes()
    if len(manifest) > 8192 or len(raw) != 4 * 2048 * 2:
        raise ValueError("unexpected split causal payload sizes")
    if hashlib.sha256(raw).hexdigest() != json.loads(manifest)["out"]["exact_sha256"]:
        raise ValueError("invalid split output certificate")
    payloads = {"gdn2-split-reference.manifest": manifest,
                "gdn2-split-reference.seal": hashlib.sha256(manifest).hexdigest().encode(),
                "gdn2-out-reference.raw": raw}
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"gdn2-rank-1.raw"}:',
         '"gdn2-rank-1.raw", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_gdn2_history(metadata, conv):"
    edit(path, anchor, """def _dictionary_gdn2_split_cell(root):
    raw = (root / "gdn2-split-reference.manifest").read_bytes()
    if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != (root / "gdn2-split-reference.seal").read_text():
        raise ValueError("split causal manifest failed authentication")
    return json.loads(raw)


def apply_dictionary_gdn2_out(inputs, weight, output):
    root, packet = _observer_directory(), _ACTIVE_PACKET
    if not root or packet is None or packet["rank"] != 1:
        return output
    root = Path(root)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return output
    import torch
    from successor_gdn_staged_holdout import digest

    step, rows = packet["step"], packet["real_rows"]
    start, stop = packet["query_starts"][slot:slot + 2]
    cell = _dictionary_gdn2_split_cell(root)["out"]
    if (stop - start != 4 or inputs.shape != (rows, 2048) or output.shape != (rows, 2048)
            or weight.shape != (2048, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))
            or digest(weight) != cell["weight_sha256"] or digest(inputs[start:stop]) != cell["input_sha256"]
            or digest(output[start:stop]) != cell["stock_by_step"][str(_dictionary_reference_step(step))]):
        raise ValueError("rank-one split replay operands or stock result changed")
    raw = (root / "gdn2-out-reference.raw").read_bytes()
    if len(raw) != 4 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cell["exact_sha256"]:
        raise ValueError("rank-one reference failed authentication")
    effective = output.clone()
    effective[start:stop].copy_(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 2048))
    if (digest(effective[:start]) != digest(output[:start]) or digest(effective[stop:]) != digest(output[stop:])
            or digest(effective[start:stop]) != cell["exact_sha256"]):
        raise ValueError("rank-one split replay changed a peer or missed its reference")
    with (root / f"dictionary-gdn2-out-apply-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, rows=rows, peers_exact=True,
                       exact_sha256=cell["exact_sha256"]), stream)
    return effective


def apply_dictionary_gdn2_history(native, layer, inputs, state, weight, bias, activation, **kwargs):
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["rank"] != 0 or not layer.prefix.endswith(".layers.2.linear_attn"):
        return native(inputs, state, weight, bias, activation, **kwargs)
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None or packet["real_rows"] != 8:
        return native(inputs, state, weight, bias, activation, **kwargs)
    import torch
    from successor_gdn_staged_holdout import digest

    step = packet["step"]
    start, stop = packet["query_starts"][slot:slot + 2]
    indices = kwargs["conv_state_indices"]
    counts = kwargs["num_accepted_tokens"]
    starts = kwargs["query_start_loc"]
    cell = _dictionary_gdn2_split_cell(root)
    if (packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or stop - start != 4 or kwargs["max_query_len"] != 4 or inputs.shape != (8, 4096)
            or inputs.stride() not in ((4096, 1), (6144, 1)) or tuple(state.shape[1:]) != (4096, 6)
            or state.stride()[1:] not in ((6, 1), (1, 4096)) or bias is not None or activation != "silu"
            or inputs.dtype != torch.bfloat16 or state.dtype != torch.bfloat16
            or indices.numel() != 2 or starts[:3].tolist() != packet["query_starts"]
            or counts[slot].item() - 1 != cell["window"]
            or [digest(row) for row in inputs[start:stop]] != cell["conv_input_sha256"]):
        raise ValueError("rank-zero split convolution descriptor changed")
    slots = indices.tolist()
    if len(set(slots)) != 2 or not all(0 < index < state.shape[0] for index in slots):
        raise ValueError("invalid rank-zero convolution state indices")
    window = cell["window"]
    span = 1 + sum((n - 1) * stride for n, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    if span != 24576 or (3 * span) * state.element_size() > 144 * 1024:
        raise ValueError("rank-zero convolution compact span exceeds its bound")
    shadow = torch.empty_strided((3, 4096, 6), (span, *state.stride()[1:]),
                                 device=state.device, dtype=state.dtype).zero_()
    initial = state.index_select(0, indices.long())
    shadow[1:].copy_(initial)
    shadow_inputs = torch.empty_strided(inputs.shape, inputs.stride(), dtype=inputs.dtype, device=inputs.device)
    shadow_inputs.copy_(inputs)
    remapped = dict(kwargs, conv_state_indices=torch.arange(1, 3, dtype=indices.dtype, device=indices.device))
    unmodified = native(shadow_inputs, shadow, weight, bias, activation, **remapped).clone()
    unmodified_state = shadow[1:].clone()
    shadow[1:].copy_(initial)
    history = shadow[slot + 1, :, window:window + 3]
    if digest(history) != cell["history_stock_sha256"] or len(cell["history"]) != 2:
        raise ValueError("rank-zero convolution stock history failed authentication")
    words = shadow[slot + 1].view(torch.int16)
    for item in cell["history"]:
        channel, column = item["channel"], item["column"]
        if not 0 <= channel < 4096 or not window <= column < window + 3:
            raise ValueError("rank-zero history mask is outside the consumed window")
        if words[channel, column].item() & 0xffff != item["stock"]:
            raise ValueError("rank-zero history word changed")
        value = item["solo"]
        words[channel, column] = value if value < 32768 else value - 65536
    if digest(history) != cell["history_solo_sha256"]:
        raise ValueError("rank-zero patched history does not equal the solo window")
    shadow_inputs.copy_(inputs)
    corrected = native(shadow_inputs, shadow, weight, bias, activation, **remapped)
    stock = native(inputs, state, weight, bias, activation, **kwargs)
    if (digest(stock) != digest(unmodified) or digest(state.index_select(0, indices.long())) != digest(unmodified_state)
            or [digest(row) for row in stock[start:stop]] != cell["conv_stock_by_step"][str(_dictionary_reference_step(step))]
            or digest(corrected[:start]) != digest(stock[:start])
            or digest(corrected[stop:]) != digest(stock[stop:])):
        raise ValueError("rank-zero compact native fidelity or peer output failed")
    result = stock.clone()
    result[start:stop].copy_(corrected[start:stop])
    with (root / f"dictionary-gdn2-history-apply-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, stock_shadow_exact=True, peer_exact=True,
                       history_words=2, effective=[digest(row) for row in result[start:stop]]), stream)
    return result


""" + anchor)
    path = "target/linear.py"
    anchor = "                capture_dictionary_gdn2_out(input_parallel, self.weight, output_parallel)"
    edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn2_out

                output_parallel = apply_dictionary_gdn2_out(input_parallel, self.weight, output_parallel)""")
    path = "target/qwen_gdn_linear_attn.py"
    edit(path,
         "            mixed_qkv_spec = replay_gdn2_convolution(\n                causal_conv1d_update,",
         "            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn2_history\n\n"
         "            mixed_qkv_spec = apply_dictionary_gdn2_history(\n                replay_gdn2_convolution,")
    edit(path,
         "                replay_gdn2_convolution,\n                self,",
         "                lambda inp, state, weight, bias, activation, **kwargs: replay_gdn2_convolution(\n"
         "                    causal_conv1d_update, self, inp, state, weight, bias, activation, **kwargs),\n                self,")
elif sys.argv[3:] == ["--dictionary-block-two-split"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def capture_dictionary_gdn2_qkvz(inputs, weight, output):"
    edit(path, anchor, """_DICTIONARY_GDN2_HISTORY = {}
_DICTIONARY_GDN2_OUT = {}


def capture_dictionary_gdn2_history(metadata, conv):
    global _PROJECTION_REFERENCE_BYTES
    directory, packet = _observer_directory(), _ACTIVE_PACKET
    if not directory or packet is None or packet["rank"] != 0:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    indices, accepted = metadata.spec_state_indices_tensor, metadata.num_accepted_tokens
    step = packet["step"]
    owners = len(packet["owners"])
    if (metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes != owners
            or indices is None or tuple(indices.shape) != (owners, 4)
            or accepted is None or accepted.numel() < owners or conv.ndim != 3
            or tuple(conv.shape[1:]) != (4096, 6) or conv.dtype != torch.bfloat16
            or step in _DICTIONARY_GDN2_HISTORY or len(_DICTIONARY_GDN2_HISTORY) == 4):
        raise ValueError("unexpected rank-zero GDN history descriptor")
    size = 4096 * 6 * 2
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError("rank-zero convolution history exceeds the panel budget")
    _PROJECTION_REFERENCE_BYTES += size
    slots = indices[slot, :].detach().clone()
    row = torch.index_select(conv, 0, slots[:1].long().clamp(0, conv.shape[0] - 1))[0]
    _DICTIONARY_GDN2_HISTORY[step] = (
        slot, slots, accepted[slot].detach().clone(), row, conv.shape[0],
    )


def capture_dictionary_gdn2_out(inputs, weight, output):
    if _ACTIVE_PACKET is not None and _ACTIVE_PACKET["rank"] == 1:
        observe_target_layer("gdn.out_input", inputs)
        _capture_dictionary_projection("out", inputs, weight, output, (2048, 2048), _DICTIONARY_GDN2_OUT)


def drain_dictionary_gdn2_split(root):
    import torch
    from successor_gdn_staged_holdout import digest

    rank = next(iter(_DICTIONARY_PLACEMENTS.values()))["rank"]
    if rank == 1:
        _drain_successor_projection_frames(
            root, "heldout-gdn2", _DICTIONARY_GDN2_OUT,
            {f"out-{step:03}" for step in _DICTIONARY_PLACEMENTS},
        )
        return
    if _DICTIONARY_GDN2_HISTORY.keys() != _DICTIONARY_PLACEMENTS.keys():
        raise ValueError("incomplete rank-zero convolution history")
    for step, (slot, indices, accepted, full, capacity) in _DICTIONARY_GDN2_HISTORY.items():
        window = int(accepted.cpu()) - 1
        native = indices.cpu().tolist()
        if not 0 <= window < 4 or not all(0 < index < capacity for index in native):
            raise ValueError("invalid native rank-zero convolution window")
        raw = full.cpu()
        data = dict(step=step, slot=slot, indices=native, capacity=capacity, window=window,
                    full_sha256=digest(raw), history_sha256=digest(raw[:, window:window + 3]))
        with (root / f"dictionary-gdn2-history-step-{step:03}.json").open("x") as stream:
            json.dump(data, stream)
        with open(root / f"dictionary-gdn2-history-step-{step:03}.raw", "xb", opener=_open_private_capture) as stream:
            stream.write(raw.contiguous().view(torch.uint8).numpy())


""" + anchor)
    anchor = '            root, "heldout-gdn2", _DICTIONARY_GDN2_FRAMES,\n            {f"qkvz-{step:03}" for step in _DICTIONARY_PLACEMENTS},\n        )'
    edit(path, anchor, anchor + "\n        drain_dictionary_gdn2_split(root)")
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "        observe_gdn_entry(self, attn_metadata, conv_state, ssm_state)"
    edit(path, anchor, anchor + """
        if self.prefix.endswith(".layers.2.linear_attn"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn2_history

            capture_dictionary_gdn2_history(attn_metadata, conv_state)""")
    path = "target/linear.py"
    anchor = '                capture_gdn_operands(2, input_parallel, self.weight, output_parallel, kind="out")'
    edit(path, anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn2_out

                capture_dictionary_gdn2_out(input_parallel, self.weight, output_parallel)""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-block-two-qkv-apply":
    plan = Path(sys.argv[4])
    manifest = (plan / "gdn2-reference.json").read_bytes()
    if len(manifest) > 8192:
        raise ValueError("oversized GDN QKV reference manifest")
    cells = json.loads(manifest)
    payloads = {"gdn2-reference.manifest": manifest,
                "gdn2-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"gdn2-rank-{rank}.raw"
        raw = (plan / name).read_bytes()
        if len(raw) != 4 * 4096 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["qkv_sha256"]:
            raise ValueError("invalid sealed GDN QKV reference rows")
        payloads[name] = raw
    for name, data in payloads.items():
        file = new / "observer/panel-1" / name
        file.write_bytes(data)
        file.chmod(0o600)
        records.append(file)
    allowlist = '"mlp1-rank-1.raw"}:'
    edit("gate/run_resident_panels.py", allowlist,
         '"mlp1-rank-1.raw", ' + ", ".join(map(json.dumps, payloads)) + '}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def _capture_dictionary_projection(kind, inputs, weight, output, shape, frames):"
    edit(path, anchor, """def apply_dictionary_gdn2_qkv(inputs, weight, output):
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return output
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return output
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    manifest = (root / "gdn2-reference.manifest").read_bytes()
    if (len(manifest) > 8192
            or hashlib.sha256(manifest).hexdigest() != (root / "gdn2-reference.seal").read_text()):
        raise ValueError("GDN QKV reference manifest failed authentication")
    cell = json.loads(manifest)[str(rank)]
    if (stop - start != 4 or inputs.shape != (rows, 2048) or weight.shape != (6144, 2048)
            or output.shape != (rows, 6144)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))
            or digest(inputs[start:stop]) != cell["input_sha256"]
            or digest(weight) != cell["weight_sha256"]
            or digest(output[start:stop]) != cell["stock_by_step"][str(_dictionary_reference_step(step))]):
        raise ValueError("GDN QKV intervention changed sealed stock operands or result")
    raw = (root / f"gdn2-rank-{rank}.raw").read_bytes()
    if len(raw) != 4 * 4096 * 2 or hashlib.sha256(raw).hexdigest() != cell["qkv_sha256"]:
        raise ValueError("GDN QKV reference failed authentication")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 4096).to(output.device)
    effective = output.clone()
    effective[start:stop, :4096].copy_(exact)
    if any(digest(a) != digest(b) for a, b in (
        (effective[:start], output[:start]), (effective[stop:], output[stop:]),
        (effective[start:stop, 4096:], output[start:stop, 4096:]),
    )):
        raise ValueError("GDN QKV intervention changed Z or a peer row")
    observe_target_layer("gdn.qkv_stock", output[:, :4096])
    with (root / f"dictionary-gdn2-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(step=step, slot=slot, rows=rows, qkv_sha256=digest(effective[start:stop, :4096]),
                       preserved=True), stream)
    return effective


""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    for inputs, output, indent in (
        ("hidden_states", "projected_states_qkvz", " " * 12),
        ("qkvz_in", "mixed_qkvz", " " * 8),
    ):
        anchor = f"{indent}    capture_dictionary_gdn2_qkvz({inputs}, self.in_proj_qkvz.weight, {output})"
        edit(path, anchor, anchor + f"""
{indent}    from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn2_qkv

{indent}    {output} = apply_dictionary_gdn2_qkv({inputs}, self.in_proj_qkvz.weight, {output})""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-mlp1-apply":
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    manifest = (plan / "mlp1-reference.json").read_bytes()
    if len(manifest) > 8192:
        raise ValueError("oversized shared gate-up reference manifest")
    cells = json.loads(manifest)
    payloads = {"mlp1-reference.manifest": manifest,
                "mlp1-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"mlp1-rank-{rank}.raw"
        raw = (plan / name).read_bytes()
        row_mask = cells[str(rank)]["row_mask"]
        if (len(raw) != 4 * 512 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]
                or not row_mask or row_mask != sorted(set(row_mask))
                or any(type(index) is not int or not 0 <= index < 4 for index in row_mask)):
            raise ValueError("shared gate-up staged rows failed their certificate")
        payloads[name] = raw
    for name, payload in payloads.items():
        file = directory / name
        file.write_bytes(payload)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"attn-hc1-rank-1.raw"}:',
         '"attn-hc1-rank-1.raw", "mlp1-reference.manifest", "mlp1-reference.seal", "mlp1-rank-0.raw", "mlp1-rank-1.raw"}:')
    anchor = "def observe_target_verifier("
    edit("gate/radiance_grouped_observer.py", anchor, """def apply_dictionary_shared_gate_up(inputs, weight, output):
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return output
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return output
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step, rows = (packet[k] for k in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    raw_manifest = (root / "mlp1-reference.manifest").read_bytes()
    if (len(raw_manifest) > 8192
            or hashlib.sha256(raw_manifest).hexdigest() != (root / "mlp1-reference.seal").read_text()):
        raise ValueError("shared gate-up manifest failed authentication")
    cell = json.loads(raw_manifest)[str(rank)]
    ids = _PACKET_ARENA[step, 0, start:stop].tolist()
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    witness = dict(positions=[46, 47, 48, 49], input_hmac=_token_hmac(key, ids),
                   proposal_hmac=packet["proposal_hmac"][slot], seed_hmac=_token_hmac(key, ids[:1]))
    if (witness != cell["witness"] or stop - start != 4 or inputs.shape != (rows, 2048)
            or weight.shape != (512, 2048) or output.shape != (rows, 512)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, output, weight))
            or digest(inputs[start:stop]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(output[start:stop]) != cell["stock_by_step"][str(_dictionary_reference_step(step))]):
        raise ValueError("shared gate-up changed the stock operands or witness")
    raw = (root / f"mlp1-rank-{rank}.raw").read_bytes()
    mask = cell["row_mask"]
    if (len(raw) != 4 * 512 * 2 or hashlib.sha256(raw).hexdigest() != cell["exact_sha256"]
            or not mask or mask != sorted(set(mask))
            or any(type(index) is not int or not 0 <= index < 4 for index in mask)):
        raise ValueError("shared gate-up reference rows failed authentication")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 512).to(output.device)
    effective = output.clone()
    for row in mask:
        effective[start + row].copy_(exact[row])
    preserved = [index for index in range(rows) if index - start not in mask]
    if not torch.equal(effective[preserved], output[preserved]):
        raise ValueError("shared gate-up intervention changed an unrelated row")
    with (root / f"dictionary-mlp1-causal-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(dict(rank=rank, step=step, slot=slot, rows=rows,
                       row_mask=mask, exact_sha256=cell["exact_sha256"],
                       peers_exact=True, effective_sha256=digest(effective[start:stop])), stream)
    return effective


""" + anchor)
    anchor = "                    observe_dictionary_mlp1_projection(kind, inputs[0], module.weight, projected)"
    edit("target/qwen4-model.py", anchor, anchor + """
                    if kind == "gate-up":
                        from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_shared_gate_up

                        effective = apply_dictionary_shared_gate_up(inputs[0], module.weight, projected)
                        observe_target_layer("mlp1.gate-up.effective", effective)
                        if effective is not projected:
                            return (effective, *output[1:]) if isinstance(output, tuple) else effective""")
elif sys.argv[3:] == ["--dictionary-mlp1-capture"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'site.startswith(("successor.layer0.", "gdn0.", "ple1.", "layer1.", "gdn1.", "hc1.", "attn_hc1."))',
         'site.startswith(("successor.layer0.", "gdn0.", "ple1.", "layer1.", "gdn1.", "hc1.", "attn_hc1.", "mlp1."))')
    anchor = "def observe_target_verifier("
    edit(path, anchor, """_DICTIONARY_MLP1_FRAMES = {}
_DICTIONARY_MLP_PROJECTIONS = {"gate-up": (2048, 512), "down": (256, 2048), "gate": (2048, 1)}


def observe_dictionary_mlp1_projection(kind, inputs, weight, output):
    global _PROJECTION_REFERENCE_BYTES
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    width, columns = _DICTIONARY_MLP_PROJECTIONS[kind]
    if (inputs.shape != (rows, width) or output.shape != (rows, columns)
            or weight.shape != (columns, width) or not weight.is_contiguous()
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))):
        raise ValueError("unexpected C# block-one shared expert descriptor")
    source, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (source, stock))
    name = f"{kind}-{step:03}"
    if (name in _DICTIONARY_MLP1_FRAMES
            or _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2):
        raise ValueError("C# shared expert capture exceeded scope")
    record = dict(rank=rank, step=step, rows=rows, focal_start=start, owner=packet["owners"][slot])
    _PROJECTION_REFERENCE_BYTES += size
    _DICTIONARY_MLP1_FRAMES[name] = (record, source.detach().clone(), stock.detach().clone(), weight.detach())


""" + anchor)
    anchor = "    _drain_gdn_entries(root)"
    edit(path, anchor, anchor + """
    if (root / "dictionary-placement.manifest").is_file():
        _drain_successor_projection_frames(
            root, "heldout-mlp1", _DICTIONARY_MLP1_FRAMES,
            {f"{kind}-{step:03}" for step in _DICTIONARY_PLACEMENTS for kind in _DICTIONARY_MLP_PROJECTIONS},
        )
""")
    path = "target/qwen4-model.py"
    anchor = '        if prefix.endswith(".layers.18.mlp"):'
    edit(path, anchor, """        if prefix.endswith(".layers.1.mlp"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_dictionary_mlp1_projection, observe_target_layer,
            )

            def capture_router(_module, inputs, output):
                observe_target_layer("mlp1.router_input", inputs[0])
                observe_target_layer("mlp1.router_logits", output[0] if isinstance(output, tuple) else output)

            def capture_shared(_module, _inputs, output):
                observe_target_layer("mlp1.shared_output", output)

            def capture_experts(_module, _inputs, kwargs, output):
                observe_target_layer("mlp1.experts_input", kwargs["hidden_states"])
                observe_target_layer("mlp1.experts_output", output)

            def capture_projection(kind):
                def observe(module, inputs, output):
                    projected = output[0] if isinstance(output, tuple) else output
                    observe_target_layer(f"mlp1.{kind}.input", inputs[0])
                    observe_target_layer(f"mlp1.{kind}.output", projected)
                    observe_dictionary_mlp1_projection(kind, inputs[0], module.weight, projected)
                return observe

            self.gate.register_forward_hook(capture_router)
            self.experts.register_forward_hook(capture_experts, with_kwargs=True)
            if self.shared_expert is not None:
                self.shared_expert.register_forward_hook(capture_shared)
                self.shared_expert.gate_up_proj.register_forward_hook(capture_projection("gate-up"))
                self.shared_expert.down_proj.register_forward_hook(capture_projection("down"))
                self.shared_expert.expert_gate.register_forward_hook(capture_projection("gate"))
""" + anchor)
    path = "target/moe_runner.py"
    anchor = '        if self.layer_name.endswith(".layers.18.mlp.experts"):'
    edit(path, anchor, """        if self.layer_name.endswith(".layers.1.mlp.experts"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("mlp1.routed_before_combine", fused_output)
""" + anchor)
    anchor = '                observe_target_layer("successor.layer3.moe.topk_weights", topk_weights)'
    edit(path, anchor, anchor + """
            if self.layer_name.endswith(".layers.1.mlp.experts"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer("mlp1.topk_ids", topk_ids)
                observe_target_layer("mlp1.topk_weights", topk_weights)""")
elif len(sys.argv) == 5 and sys.argv[3] in ("--dictionary-attn-hc1-apply", "--coalescing-attn-hc1-apply"):
    coalescing = sys.argv[3] == "--coalescing-attn-hc1-apply"
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    manifest = (plan / "attn-hc1-reference.json").read_bytes()
    if len(manifest) > 8192:
        raise ValueError("oversized attention HC reference manifest")
    cells = json.loads(manifest)
    payloads = {"attn-hc1-reference.manifest": manifest,
                "attn-hc1-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"attn-hc1-rank-{rank}.raw"
        raw = (plan / name).read_bytes()
        if len(raw) != 4 * 272 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("attention HC staged rows failed their certificate")
        payloads[name] = raw
    for name, payload in payloads.items():
        file = directory / name
        file.write_bytes(payload)
        file.chmod(0o600)
        records.append(file)
    allowlist_end = '"ple1-rank-1.raw"' if coalescing else '"dictionary-placement.seal"'
    edit("gate/run_resident_panels.py", allowlist_end + '}:',
         allowlist_end + ', "attn-hc1-reference.manifest", "attn-hc1-reference.seal", '
         '"attn-hc1-rank-0.raw", "attn-hc1-rank-1.raw"}:')
    path = "gate/radiance_grouped_observer.py"
    if coalescing:
        original = HC_CAUSAL_OBSERVER.rstrip()
    else:
        source = (new / path).read_text()
        start = source.index("def apply_dictionary_hc(")
        end = source.index("\n\ndef ", start)
        original = source[start:end]
    generic = original.replace(
        "def apply_dictionary_hc(inputs, weight, output):",
        'def apply_dictionary_hc(inputs, weight, output, *, reference="hc0", row=3):',
    ).replace('"hc0-reference.manifest"', 'f"{reference}-reference.manifest"'
    ).replace('"hc0-reference.seal"', 'f"{reference}-reference.seal"'
    ).replace('f"hc0-rank-{rank}.raw"', 'f"{reference}-rank-{rank}.raw"'
    ).replace("    effective[start + 3, :256].copy_(exact[3, :256].to(output.device))",
              "    effective[start + row, :256].copy_(exact[row, :256].to(output.device))"
    ).replace("[:start + 3]", "[:start + row]"
    ).replace("[start + 4:]", "[start + row + 1:]"
    ).replace("position=49", "position=46 + row"
    ).replace('f"dictionary-hc-causal-rank-{rank}-step-{step:03}.json"',
              """f"dictionary-{'hc' if reference == 'hc0' else reference}-causal-rank-{rank}-step-{step:03}.json" """.rstrip())
    if generic == original or "position=46 + row" not in generic:
        raise ValueError("failed to generalize the scoped low-rank substitution")
    if coalescing:
        generic = generic.replace("positions=[46, 47, 48, 49]", "positions=[32, 33, 34, 35]"
                                 ).replace("position=46 + row", "position=32 + row")
        anchor = "def observe_target_verifier("
        edit(path, anchor, generic + "\n\n\n" + anchor)
    else:
        edit(path, original, generic)
    anchor = '                capture_dictionary_attn_hc1("down", xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)'
    edit("target/hyperconnection.py", anchor, anchor + f"""
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_hc

                down_and_injection = apply_dictionary_hc(xn, self.input_mix_weight_down_block_inject.weight,
                                                         down_and_injection, reference="attn-hc1", row={3 if coalescing else 2})
                observe_target_layer("attn_hc1.down_effective", down_and_injection)""")
elif sys.argv[3:] in (["--dictionary-attn-hc1-capture"], ["--coalescing-attn-hc1-capture"]):
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_target_verifier("
    edit(path, anchor, """_DICTIONARY_ATTN_HC1_FRAMES = {}


def capture_dictionary_attn_hc1(kind, inputs, weight, output):
    global _PROJECTION_REFERENCE_BYTES
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    width, columns = {"down": (8192, 272), "up": (256, 8192)}[kind]
    if (inputs.shape != (rows, width) or output.shape != (rows, columns)
            or weight.shape != (columns, width) or not weight.is_contiguous()
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))):
        raise ValueError("unexpected C# block-one attention HyperConnection descriptor")
    source, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (source, stock))
    name = f"{kind}-{step:03}"
    if (name in _DICTIONARY_ATTN_HC1_FRAMES
            or _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2):
        raise ValueError("C# attention HyperConnection capture exceeded scope")
    record = dict(rank=rank, step=step, rows=rows, focal_start=start, owner=packet["owners"][slot])
    _PROJECTION_REFERENCE_BYTES += size
    _DICTIONARY_ATTN_HC1_FRAMES[name] = (record, source.detach().clone(), stock.detach().clone(), weight.detach())


""" + anchor)
    anchor = "    _drain_gdn_entries(root)"
    edit(path, anchor, anchor + """
    if (root / "dictionary-placement.manifest").is_file():
        _drain_successor_projection_frames(
            root, "heldout-attn-hc1", _DICTIONARY_ATTN_HC1_FRAMES,
            {f"{kind}-{step:03}" for step in _DICTIONARY_PLACEMENTS for kind in ("down", "up")},
        )
""")
    if sys.argv[3] == "--coalescing-attn-hc1-capture":
        edit(path, '    if (root / "dictionary-placement.manifest").is_file():\n'
                   '        _drain_successor_projection_frames(\n'
                   '            root, "heldout-attn-hc1", _DICTIONARY_ATTN_HC1_FRAMES,\n'
                   '            {f"{kind}-{step:03}" for step in _DICTIONARY_PLACEMENTS for kind in ("down", "up")},',
             '    if (root / "target-heldout-event").is_file():\n'
             '        _drain_successor_projection_frames(\n'
             '            root, "heldout-attn-hc1", _DICTIONARY_ATTN_HC1_FRAMES,\n'
             '            {f"{kind}-{step:03}" for step in (3, 6, 12, 21) for kind in ("down", "up")},')
    edit(path, 'site.startswith(("successor.layer0.", "gdn0.", "ple1.", "layer1.", "gdn1.", "hc1."))',
         'site.startswith(("successor.layer0.", "gdn0.", "ple1.", "layer1.", "gdn1.", "hc1.", "attn_hc1."))')
    path = "target/hyperconnection.py"
    source = (new / path).read_text()
    start = source.index("    def mix(")
    finish = source.index("    def combine_and_mix(", start)
    mix = source[start:finish]
    updated = mix
    for old_text, new_text in (
        ('        if trace_layer_zero:\n            from ',
         '        trace_attn_hc1 = self.input_mix_weight_up.prefix.endswith(\n'
         '            ".layers.1.attn_hyper_connection.input_mix_weight_up"\n'
         '        )\n'
         '        if trace_attn_hc1:\n'
         '            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_attn_hc1, observe_target_layer\n'
         '            observe_target_layer("attn_hc1.mix_input", hidden_states)\n'
         '        if trace_layer_zero:\n            from '),
        ('        if trace_layer_zero:\n            observe_target_layer("successor.layer0.hc_norm", xn)',
         '        if trace_attn_hc1:\n            observe_target_layer("attn_hc1.norm", xn)\n'
         '        if trace_layer_zero:\n            observe_target_layer("successor.layer0.hc_norm", xn)'),
        ('            down_and_injection = self.input_mix_weight_down_block_inject(xn)',
         '            down_and_injection = self.input_mix_weight_down_block_inject(xn)\n'
         '            if trace_attn_hc1:\n'
         '                observe_target_layer("attn_hc1.down_packed", down_and_injection)\n'
         '                capture_dictionary_attn_hc1("down", xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)'),
        ('        if trace_layer_zero:\n            observe_target_layer("successor.layer0.hc_up", gate)',
         '        if trace_attn_hc1:\n'
         '            observe_target_layer("attn_hc1.silu", lowrank)\n'
         '            observe_target_layer("attn_hc1.up", gate)\n'
         '            capture_dictionary_attn_hc1("up", lowrank, self.input_mix_weight_up.weight, gate)\n'
         '        if trace_layer_zero:\n            observe_target_layer("successor.layer0.hc_up", gate)'),
    ):
        if updated.count(old_text) != 1:
            raise ValueError(f"attention HC trace anchor changed: {old_text!r}")
        updated = updated.replace(old_text, new_text)
    edit(path, mix, updated)
elif sys.argv[3:] == ["--coalescing-gdn1-entry"]:
    marker = new / "observer/panel-1/target-gdn1-followup"
    marker.touch()
    records.append(marker)
    edit("gate/run_resident_panels.py", '"attn-hc1-rank-1.raw"}:',
         '"attn-hc1-rank-1.raw", "target-gdn1-followup"}:')
elif sys.argv[3:] == ["--coalescing-gdn1-prefill-writer"]:
    marker = new / "observer/panel-1/target-gdn1-prefill-writer"
    marker.touch()
    records.append(marker)
    edit("gate/run_resident_panels.py", '"target-gdn1-followup"}:',
         '"target-gdn1-followup", "target-gdn1-prefill-writer"}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = "def _prepare_gdn_entries(conv, recurrent):"
    edit(path, anchor, """_GDN1_PREFILL_WRITES = []
_GDN1_PREFILL_WRITE_BYTES = 0


def observe_gdn1_prefill_write(layer, ssm_state, final_state, slots, starts):
    global _GDN1_PREFILL_WRITE_BYTES
    directory = _observer_directory()
    if (not directory or not (Path(directory) / "target-gdn1-prefill-writer").is_file()
            or not layer.prefix.endswith(".layers.1.linear_attn")
            or not (Path(directory) / "packet-enabled").is_file()):
        return
    import torch

    if not (slots.ndim == 1 and 0 < slots.numel() <= 2 and final_state.shape[0] == slots.numel()
            and starts is not None and starts.numel() == slots.numel() + 1
            and final_state.shape[1:] == ssm_state.shape[1:] and final_state.dtype == ssm_state.dtype):
        raise ValueError("unexpected native prefill writer layout")
    byte_count = 2 * final_state.numel() * final_state.element_size()
    if _GDN1_PREFILL_WRITE_BYTES + byte_count > 32 * 1024**2:
        raise ValueError("native prefill writer capture exceeds fixed byte budget")
    _GDN1_PREFILL_WRITE_BYTES += byte_count
    stored = torch.index_select(ssm_state, 0, slots.long().clamp(0, ssm_state.shape[0] - 1))
    _GDN1_PREFILL_WRITES.append((len(_PACKET_RECORDS), ssm_state.shape[0], slots.detach().clone(),
                                starts.detach().clone(), final_state.detach().clone(), stored))


def _drain_gdn1_prefill_writes(root):
    import torch

    rank = _PACKET_RECORDS[0]["rank"]
    records = []
    for next_step, capacity, slots, starts, produced, stored in _GDN1_PREFILL_WRITES:
        starts = starts.tolist()
        physical_slots = slots.tolist()
        if (len(set(physical_slots)) != len(physical_slots)
                or any(not 0 < slot < capacity for slot in physical_slots)
                or starts[0] != 0 or any(a >= b for a, b in zip(starts, starts[1:]))):
            raise ValueError("native prefill writer coordinates failed drain validation")
        for index, slot in enumerate(physical_slots):
            before = produced[index].cpu().contiguous().view(torch.uint8).numpy()
            after = stored[index].cpu().contiguous().view(torch.uint8).numpy()
            records.append(dict(next_step=next_step, slot=slot, query_rows=starts[index + 1] - starts[index],
                                produced_sha256=hashlib.sha256(before).hexdigest(),
                                stored_sha256=hashlib.sha256(after).hexdigest()))
    with (root / f"gdn1-prefill-writer-rank-{rank}.json").open("x") as stream:
        json.dump(records, stream)


""" + anchor)
    anchor = "    _drain_gdn_entries(root)"
    edit(path, anchor, anchor + """
    if (root / "target-gdn1-prefill-writer").is_file():
        _drain_gdn1_prefill_writes(root)""")
    anchor = "            scatter_states(ssm_state, last_recurrent_state, prefill_state_indices)"
    edit("target/qwen_gdn_linear_attn.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_write

            observe_gdn1_prefill_write(self, ssm_state, last_recurrent_state, prefill_state_indices,
                                       attn_metadata.prefill_query_start_loc)""")
elif sys.argv[3:] == ["--coalescing-gdn1-prefill-operands"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def _drain_gdn1_prefill_writes(root):"
    edit(path, anchor, """_GDN1_PREFILL_OPERANDS = []
_GDN1_PREFILL_OPERAND_BYTES = 0


def observe_gdn1_prefill_operands(layer, slots, starts, state, **operands):
    global _GDN1_PREFILL_OPERAND_BYTES
    directory = _observer_directory()
    if (not directory or not (Path(directory) / "target-gdn1-prefill-writer").is_file()
            or not layer.prefix.endswith(".layers.1.linear_attn")
            or not (Path(directory) / "packet-enabled").is_file()):
        return
    if state.shape[0] != slots.numel():
        raise ValueError("prefill initial state does not match the selected cache slots")
    size = sum(t.numel() * t.element_size() for t in (*operands.values(), state))
    if _GDN1_PREFILL_OPERAND_BYTES + size > 24 * 1024**2:
        raise ValueError("native prefill operand capture exceeds fixed byte budget")
    _GDN1_PREFILL_OPERAND_BYTES += size
    _GDN1_PREFILL_OPERANDS.append((len(_PACKET_RECORDS), slots.detach().clone(), starts.detach().clone(),
                                  state.detach().clone(), layer.gdn_prefill_backend,
                                  {key: t.detach().clone() for key, t in operands.items()}))


def _drain_gdn1_prefill_operands(root):
    import torch

    rank = _PACKET_RECORDS[0]["rank"]
    records = []
    for next_step, slots, starts, states, backend, operands in _GDN1_PREFILL_OPERANDS:
        starts = starts.tolist()
        slots = slots.tolist()
        for index, slot in enumerate(slots):
            begin, end = starts[index:index + 2]
            fingerprints = {}
            for name, tensor in operands.items():
                if tensor.shape[0] == starts[-1]:
                    selected = tensor[begin:end]
                elif tensor.ndim >= 2 and tensor.shape[0] == 1 and tensor.shape[1] == starts[-1]:
                    selected = tensor[:, begin:end]
                else:
                    raise ValueError(f"unexpected prefill token axis for {name}")
                fingerprints[name] = hashlib.sha256(selected.cpu().contiguous().view(
                    torch.uint8).numpy()).hexdigest()
            state = states[index].cpu().contiguous().view(torch.uint8).numpy()
            fingerprints["initial_state"] = hashlib.sha256(state).hexdigest()
            records.append(dict(next_step=next_step, slot=slot, query_rows=end - begin,
                                backend=backend, fingerprints=fingerprints))
    with (root / f"gdn1-prefill-operands-rank-{rank}.json").open("x") as stream:
        json.dump(records, stream)


""" + anchor)
    anchor = "        _drain_gdn1_prefill_writes(root)"
    edit(path, anchor, anchor + "\n        _drain_gdn1_prefill_operands(root)")
    anchor = """                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = self.chunk_gated_delta_rule("""
    edit("target/qwen_gdn_linear_attn.py", anchor, """
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc, initial_state,
                    query=query_non_spec, key=key_non_spec, value=value_non_spec,
                    gate=g_non_spec, beta=beta_non_spec,
                )
""" + anchor)
elif sys.argv[3:] == ["--coalescing-gdn1-prefill-projections"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "def observe_gdn1_prefill_operands(layer, slots, starts, state, **operands):",
         'def observe_gdn1_prefill_operands(layer, slots, starts, state, *, phase="kernel", **operands):')
    edit(path, '    if state.shape[0] != slots.numel():', '    if state is not None and state.shape[0] != slots.numel():')
    edit(path, 'for t in (*operands.values(), state))', 'for t in (*operands.values(), state) if t is not None)')
    edit(path, '                                  state.detach().clone(), layer.gdn_prefill_backend,',
         '                                  None if state is None else state.detach().clone(),\n'
         '                                  layer.gdn_prefill_backend, phase,')
    edit(path, "for next_step, slots, starts, states, backend, operands in _GDN1_PREFILL_OPERANDS:",
         "for next_step, slots, starts, states, backend, phase, operands in _GDN1_PREFILL_OPERANDS:")
    edit(path, """            state = states[index].cpu().contiguous().view(torch.uint8).numpy()
            fingerprints["initial_state"] = hashlib.sha256(state).hexdigest()
            records.append(dict(next_step=next_step, slot=slot, query_rows=end - begin,
                                backend=backend, fingerprints=fingerprints))""",
         """            if states is not None:
                state = states[index].cpu().contiguous().view(torch.uint8).numpy()
                fingerprints["initial_state"] = hashlib.sha256(state).hexdigest()
            cell = dict(next_step=next_step, slot=slot, query_rows=end - begin,
                        backend=backend, fingerprints=fingerprints)
            if phase != "kernel":
                cell["phase"] = phase
            records.append(cell)""")
    anchor = "def _drain_gdn1_prefill_operands(root):"
    edit(path, anchor, """def observe_gdn1_prefill_projection(layer, metadata, hidden, packed_qkvz, ba):
    if (metadata is None or metadata.num_prefills == 0 or metadata.num_decodes
            or metadata.num_spec_decodes or metadata.spec_sequence_masks is not None):
        return
    tokens = metadata.num_actual_tokens
    if not 0 < tokens <= 64:
        return
    observe_gdn1_prefill_operands(
        layer, metadata.prefill_state_indices, metadata.prefill_query_start_loc, None,
        phase="projection", hidden=hidden[:tokens], qkvz=packed_qkvz[:tokens], ba=ba[:tokens],
    )


""" + anchor)
    path = "target/qwen_gdn_linear_attn.py"
    hip = '            projected_states_ba = projected_states_ba.view(num_tokens, -1)'
    edit(path, hip, hip + """
            if self.prefix.endswith(".layers.1.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_projection

                metadata = get_forward_context().attn_metadata
                observe_gdn1_prefill_projection(self, metadata.get(self.prefix) if isinstance(metadata, dict) else None,
                                                hidden_states, projected_states_qkvz, projected_states_ba)
""")
    cuda = '        if self.prefix.endswith(".layers.0.linear_attn"):\n            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n\n            observe_target_layer("gdn0.qkvz_raw", mixed_qkvz)'
    edit(path, cuda, """        if self.prefix.endswith(".layers.1.linear_attn"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_projection

            metadata = get_forward_context().attn_metadata
            observe_gdn1_prefill_projection(self, metadata.get(self.prefix) if isinstance(metadata, dict) else None,
                                            hidden_states, mixed_qkvz, ba)
""" + cuda)
elif sys.argv[3:] == ["--coalescing-prefill-decoder-frontier"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "_GDN1_PREFILL_OPERAND_BYTES + size > 24 * 1024**2",
         "_GDN1_PREFILL_OPERAND_BYTES + size > 32 * 1024**2")
    anchor = "def observe_gdn1_prefill_projection("
    edit(path, anchor, """def observe_prefill_decoder_boundary(layer, phase, **operands):
    if not layer.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn")):
        return
    from vllm.forward_context import get_forward_context

    mapping = get_forward_context().attn_metadata
    metadata = mapping.get(layer.prefix) if isinstance(mapping, dict) else None
    if (metadata is None or metadata.num_prefills == 0 or metadata.num_decodes
            or metadata.num_spec_decodes or metadata.spec_sequence_masks is not None):
        return
    tokens = metadata.num_actual_tokens
    if not 0 < tokens <= 64:
        return
    observe_gdn1_prefill_operands(
        layer, metadata.prefill_state_indices, metadata.prefill_query_start_loc, None,
        phase=phase, **{name: value[:tokens] for name, value in operands.items()},
    )


""" + anchor)
    edit(path, 'or not layer.prefix.endswith(".layers.1.linear_attn")\n'
               '            or not (Path(directory) / "packet-enabled").is_file()):\n'
               '        return\n    if state is not None',
         'or (not phase.startswith("layer0.") and not layer.prefix.endswith(".layers.1.linear_attn"))\n'
         '            or not (Path(directory) / "packet-enabled").is_file()):\n'
         '        return\n    if state is not None')
    path = "target/qwen4-model.py"
    anchor = '        if self.layer_idx == 0:\n            observe_target_layer("successor.layer0.layer_input", hidden_states)'
    edit(path, anchor, """        from vllm.v1.worker.gpu.radiance_grouped_observer import observe_prefill_decoder_boundary

        if self.layer_idx == 0:
            observe_prefill_decoder_boundary(self.linear_attn, "layer0.input", hidden=hidden_states)
""" + anchor)
    for phase, marker, tensor in (
        ("layer0.attention_input", "successor.layer0.attention_input", "block_input"),
        ("layer0.attention_result", "successor.layer0.attention_result", "attn_out"),
        ("layer0.mlp_input", "successor.layer0.mlp.input", "block_input"),
    ):
        anchor = f'observe_target_layer("{marker}", {tensor})'
        path_source = (new / path).read_text()
        line, = [line for line in path_source.splitlines() if line.strip() == anchor]
        indent = line[:len(line) - len(line.lstrip())]
        edit(path, line, line + "\n" + indent +
             f'observe_prefill_decoder_boundary(self.linear_attn, "{phase}", hidden={tensor})')
elif sys.argv[3:] == ["--coalescing-prefill-gdn0-operands"]:
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'phase="projection", hidden=hidden[:tokens], qkvz=packed_qkvz[:tokens], ba=ba[:tokens],',
         'phase="layer0.projection" if layer.prefix.endswith(".layers.0.linear_attn") else "projection",\n'
         '        hidden=hidden[:tokens], qkvz=packed_qkvz[:tokens], ba=ba[:tokens],')
    path = "target/qwen_gdn_linear_attn.py"
    anchor = 'if self.prefix.endswith(".layers.1.linear_attn"):\n'
    hook = 'from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_projection'
    for indent in ("            ", "        "):
        edit(path, "\n" + indent + anchor + indent + "    " + hook,
             "\n" + indent + 'if self.prefix.endswith((".layers.0.linear_attn", ".layers.1.linear_attn")):\n'
             + indent + "    " + hook)
    edit(path, 'query=query_non_spec, key=key_non_spec, value=value_non_spec,\n'
               '                    gate=g_non_spec, beta=beta_non_spec,',
         'phase="layer0.kernel" if self.prefix.endswith(".layers.0.linear_attn") else "kernel",\n'
         '                    query=query_non_spec, key=key_non_spec, value=value_non_spec,\n'
         '                    gate=g_non_spec, beta=beta_non_spec,')
    path = "target/qwen4-model.py"
    edit(path, '        if self.layer_idx == 0:\n'
               '            observe_prefill_decoder_boundary(self.linear_attn, "layer0.input", hidden=hidden_states)\n', '')
    edit(path, '            observe_prefill_decoder_boundary(self.linear_attn, "layer0.mlp_input", hidden=block_input)\n', '')
elif sys.argv[3:] == ["--coalescing-prefill-gdn0-output"]:
    anchor = 'def observe_gdn1_prefill_operands(layer, slots, starts, state, *, phase="kernel", **operands):'
    edit("gate/radiance_grouped_observer.py", anchor, anchor + """
    if phase in ("layer0.projection", "layer0.kernel"):
        return
""")
    path = "target/qwen_gdn_linear_attn.py"
    anchor = "            # Init cache\n            scatter_states(ssm_state, last_recurrent_state, prefill_state_indices)"
    edit(path, anchor, """            if self.prefix.endswith(".layers.0.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_gdn1_prefill_operands

                observe_gdn1_prefill_operands(
                    self, prefill_state_indices, attn_metadata.prefill_query_start_loc,
                    None, phase="layer0.recurrent", output=core_attn_out_non_spec,
                )
""" + anchor)
    path = "target/linear.py"
    anchor = '            observe_target_layer("gdn0.out_local", output_parallel)'
    edit(path, anchor, anchor + """
            from vllm.forward_context import get_forward_context
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_prefill_decoder_boundary

            context = get_forward_context()
            layer = context.no_compile_layers.get(self.prefix.removesuffix(".out_proj"))
            if layer is not None:
                observe_prefill_decoder_boundary(layer, "layer0.out_projection",
                                                 normalized=input_parallel, local=output_parallel)
""")
elif sys.argv[3:] == ["--coalescing-prefill-gdn0-certificate"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def _drain_gdn1_prefill_operands(root):"
    edit(path, anchor, """_GDN0_PREFILL_WEIGHT = None


def retain_prefill_gdn0_weight(weight):
    global _GDN0_PREFILL_WEIGHT
    directory = _observer_directory()
    if not directory or not (Path(directory) / "packet-enabled").is_file():
        return
    if weight.shape != (2048, 2048) or str(weight.dtype) != "torch.bfloat16":
        raise ValueError("unexpected Block 0 rank-local output weight")
    if _GDN0_PREFILL_WEIGHT is None:
        _GDN0_PREFILL_WEIGHT = weight.detach()
    elif _GDN0_PREFILL_WEIGHT.data_ptr() != weight.data_ptr():
        raise ValueError("Block 0 projection weight changed within the panel")


""" + anchor)
    anchor = '            if states is not None:\n                state = states[index].cpu().contiguous().view(torch.uint8).numpy()'
    edit(path, anchor, """            if phase == "layer0.out_projection" and end - begin == 32 and next_step in (3, 6, 12, 21):
                if _GDN0_PREFILL_WEIGHT is None:
                    raise ValueError("missing live Block 0 output weight")
                live = _GDN0_PREFILL_WEIGHT.cpu().contiguous().view(torch.uint8).numpy()
                payload = {name: value[begin:end].cpu().contiguous() for name, value in operands.items()}
                if any(t.shape != (32, 2048) or t.dtype != torch.bfloat16 for t in payload.values()):
                    raise ValueError("unexpected retained Block 0 prefill operand layout")
                payload["weight_sha256"] = hashlib.sha256(live).hexdigest()
                with open(root / f"gdn0-prefill-proj-rank-{rank}-step-{next_step:03}.pt",
                          "xb", opener=_open_private_capture) as stream:
                    torch.save(payload, stream)
""" + anchor)
    anchor = '                observe_prefill_decoder_boundary(layer, "layer0.out_projection",'
    edit("target/linear.py", anchor, """                from vllm.v1.worker.gpu.radiance_grouped_observer import retain_prefill_gdn0_weight

                retain_prefill_gdn0_weight(self.weight)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] in ("--coalescing-prefill-gdn0-apply",
                                           "--independent-prefill-gdn0-apply"):
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    manifest = (plan / "prefill-gdn0-reference.json").read_bytes()
    if len(manifest) > 16384:
        raise ValueError("oversized Block 0 prefill manifest")
    cells = json.loads(manifest)
    data = {"prefill-gdn0-reference.manifest": manifest,
            "prefill-gdn0-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        raw = (plan / f"rank-{rank}.raw").read_bytes()
        if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("Block 0 prefill reference payload failed authentication")
        data[f"prefill-gdn0-rank-{rank}.raw"] = raw
    for name, content in data.items():
        file = directory / name
        file.write_bytes(content)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"target-gdn1-prefill-writer"}:',
         '"target-gdn1-prefill-writer", ' + ", ".join(json.dumps(name) for name in data) + '}:')
    if sys.argv[3] == "--coalescing-prefill-gdn0-apply":
        anchor = "def retain_prefill_gdn0_weight(weight):"
        edit("gate/radiance_grouped_observer.py", anchor, """def apply_gdn0_prefill_reference(layer, inputs, weight, output):
    directory = _observer_directory()
    if not directory:
        return output
    import torch
    from vllm.forward_context import get_forward_context
    from successor_gdn_staged_holdout import digest

    root = Path(directory)
    if (not (root / "packet-enabled").is_file()
            or not (root / "prefill-gdn0-reference.seal").is_file()):
        return output
    mapping = get_forward_context().attn_metadata
    metadata = mapping.get(layer.prefix) if isinstance(mapping, dict) else None
    if (metadata is None or metadata.num_prefills == 0 or metadata.num_decodes
            or metadata.num_spec_decodes or metadata.spec_sequence_masks is not None):
        return output
    starts = metadata.prefill_query_start_loc.tolist()
    focal = [(i, start, end) for i, (start, end) in enumerate(zip(starts, starts[1:])) if end - start == 32]
    if not focal:
        return output
    (index, start, end), = focal
    slot = int(metadata.prefill_state_indices[index].item())
    step, rank = len(_PACKET_RECORDS), layer.tp_rank
    payload = (root / "prefill-gdn0-reference.manifest").read_bytes()
    if len(payload) > 16384 or hashlib.sha256(payload).hexdigest() != (root / "prefill-gdn0-reference.seal").read_text():
        raise ValueError("Block 0 prefill reference manifest failed authentication")
    cell = json.loads(payload)[str(rank)]
    arm, = [row for row in cell["placements"] if row["step"] == step]
    if (arm["slot"] != slot or arm["rows"] != end - start or inputs.shape != output.shape
            or inputs.ndim != 2 or inputs.shape[1] != 2048 or end > inputs.shape[0]
            or weight.shape != (2048, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))
            or digest(inputs[start:end]) != cell["input_sha256"]
            or digest(weight) != cell["weight_sha256"]
            or digest(output[start:end]) != arm["stock_sha256"]):
        raise ValueError("Block 0 prefill causal geometry, operands, or stock result changed")
    raw = (root / f"prefill-gdn0-rank-{rank}.raw").read_bytes()
    if len(raw) != 32 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != cell["exact_sha256"]:
        raise ValueError("Block 0 prefill CPU reference failed authentication")
    effective = output.clone()
    effective[start:end].copy_(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                               .view(32, 2048).to(output.device))
    if not torch.equal(output[:start], effective[:start]) or not torch.equal(output[end:], effective[end:]):
        raise ValueError("Block 0 prefill causal intervention changed peer rows")
    receipt = dict(rank=rank, step=step, slot=slot, rows=32, peers_exact=True,
                   effective_sha256=digest(effective[start:end]))
    with (root / f"prefill-gdn0-causal-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(receipt, stream)
    return effective


""" + anchor)
        anchor = """                observe_prefill_decoder_boundary(layer, "layer0.out_projection",
                                                 normalized=input_parallel, local=output_parallel)"""
        edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_gdn0_prefill_reference

                output_parallel = apply_gdn0_prefill_reference(layer, input_parallel, self.weight, output_parallel)
""")
elif len(sys.argv) == 5 and sys.argv[3] == "--dictionary-ple-sealed-placement":
    reference = Path(sys.argv[4]) / "panel-1/observer"
    selector = []
    for step, slot, rows in ((1, 0, 4), (7, 0, 8), (11, 1, 8), (15, 0, 4)):
        packet = json.loads((reference / f"packet-rank-0-step-{step:03}.json").read_text())
        peer = json.loads((reference / f"packet-rank-1-step-{step:03}.json").read_text())
        starts = packet["query_starts"]
        identity_fields = ("query_starts", "real_rows", "graph_mode", "positions", "input_hmac",
                           "proposal_hmac", "seed_hmac")
        if (packet["real_rows"] != rows or packet["graph_mode"] != "NONE"
                or packet["positions"][starts[slot]:starts[slot + 1]] != [46, 47, 48, 49]
                or any(packet[key] != peer[key] for key in identity_fields)):
            raise ValueError("sealed placement plan requires the agreed frozen layout")
        selector.append(dict(control_step=step, slot=slot, **{key: packet[key] for key in identity_fields}))
    payload = json.dumps(selector, sort_keys=True).encode()
    directory = new / "observer/panel-1"
    for name, data in (("dictionary-placement.manifest", payload),
                       ("dictionary-placement.seal", hashlib.sha256(payload).hexdigest().encode())):
        file = directory / name
        file.write_bytes(data)
        records.append(file)
    edit("gate/run_resident_panels.py", '"ple1-rank-1.raw"}:',
         '"ple1-rank-1.raw", "dictionary-placement.manifest", "dictionary-placement.seal"}:')
    path = "gate/radiance_grouped_observer.py"
    anchor = 'def _heldout_event_slot(root, packet):'
    edit(path, anchor, """_DICTIONARY_PLACEMENTS = {}
_DICTIONARY_PLACEMENT_REJECTS = set()
_DICTIONARY_PLACEMENT_PLAN = None


def _select_dictionary_placement(root, packet):
    global _DICTIONARY_PLACEMENT_PLAN
    step = packet["step"]
    if step in _DICTIONARY_PLACEMENTS:
        return _DICTIONARY_PLACEMENTS[step]["slot"]
    if step in _DICTIONARY_PLACEMENT_REJECTS or len(_DICTIONARY_PLACEMENTS) == 4:
        return None
    if _DICTIONARY_PLACEMENT_PLAN is None:
        manifest = (root / "dictionary-placement.manifest").read_bytes()
        if (len(manifest) > 8192
                or hashlib.sha256(manifest).hexdigest() != (root / "dictionary-placement.seal").read_text()):
            raise ValueError("dictionary placement manifest failed authentication")
        _DICTIONARY_PLACEMENT_PLAN = json.loads(manifest)
    expected = _DICTIONARY_PLACEMENT_PLAN[len(_DICTIONARY_PLACEMENTS)]
    starts, rows = packet["query_starts"], packet["real_rows"]
    if (packet["graph_mode"], starts, rows, packet["proposal_hmac"]) != (
            expected["graph_mode"], expected["query_starts"], expected["real_rows"], expected["proposal_hmac"]):
        _DICTIONARY_PLACEMENT_REJECTS.add(step)
        return None
    ids, positions = _PACKET_ARENA[step, :2, :rows].cpu().tolist()
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    spans = list(zip(starts, starts[1:]))
    inputs = [_token_hmac(key, ids[start:stop]) for start, stop in spans]
    seeds = [_token_hmac(key, ids[start:start + 1]) for start, _ in spans]
    if (positions, inputs, seeds) != (expected["positions"], expected["input_hmac"], expected["seed_hmac"]):
        _DICTIONARY_PLACEMENT_REJECTS.add(step)
        return None
    _DICTIONARY_PLACEMENTS[step] = dict(step=step, rank=packet["rank"], **expected)
    return expected["slot"]


def _dictionary_reference_step(step):
    return _DICTIONARY_PLACEMENTS.get(step, {}).get("control_step", step)


""" + anchor)
    anchor = '    slots = {1: (0, 4), 7: (0, 8), 11: (1, 8), 15: (0, 4)}'
    edit(path, anchor, """    if (root / "dictionary-placement.manifest").is_file():
        return _select_dictionary_placement(root, packet)
""" + anchor)
    for old_expression in ('plan["stock_by_step"][str(step)]', 'cell["stock_by_step"][str(step)]'):
        source = (new / path).read_text()
        count = 1 if old_expression.startswith("plan") else 2
        if source.count(old_expression) != count:
            raise ValueError("dictionary projection reference anchors changed")
        result = source.replace(old_expression, old_expression.replace("str(step)", "str(_dictionary_reference_step(step))"))
        compile(result, path, "exec")
        (new / path).write_text(result)
    anchor = '        return _ACTIVE_PACKET is not None and _ACTIVE_PACKET["step"] in (1, 7, 11, 15)'
    edit(path, anchor, '        return _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None')
    anchor = "    _drain_gdn_entries(root)"
    edit(path, anchor, anchor + """
    if (root / "dictionary-placement.manifest").is_file():
        if len(_DICTIONARY_PLACEMENTS) != 4:
            raise ValueError(f"expected four authenticated dictionary placements, got {len(_DICTIONARY_PLACEMENTS)}")
        placements = list(_DICTIONARY_PLACEMENTS.values())
        with (root / f"dictionary-placement-rank-{placements[0]['rank']}.json").open("x") as stream:
            json.dump(placements, stream)
""")
    for name, old_set in (("kv", '{"kv-001", "kv-007", "kv-011", "kv-015"}'),
                      ("down", '{"down-001", "down-007", "down-011", "down-015"}'),
                      ("out", '{"out-001", "out-007", "out-011", "out-015"}')):
        edit(path, old_set, f'({{f"{name}-{{step:03}}" for step in _DICTIONARY_PLACEMENTS}}'
                        f' if (root / "dictionary-placement.manifest").is_file() else {old_set})')
elif sys.argv[3:] == ["--dictionary-ple-guard-evidence"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = '        raise ValueError("held-out event packet geometry differs from stock admission")'
    edit(path, anchor, """        # Preserve the failed admission before unwinding the resident session.
        # Hash input IDs; no raw tokens or state leave the worker.
        actual_rows = packet["real_rows"]
        starts = packet["query_starts"]
        key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
        snapshot = _PACKET_ARENA[step, :2, :actual_rows].cpu()
        ids, positions = snapshot.tolist()
        owners = [
            dict(slot=owner, positions=positions[first:last], input_hmac=_token_hmac(key, ids[first:last]),
                 proposal_hmac=packet["proposal_hmac"][owner])
            for owner, (first, last) in enumerate(zip(starts, starts[1:]))
        ]
        receipt = dict(rank=packet["rank"], step=step, graph_mode=packet["graph_mode"],
                       expected_rows=rows, expected_slot=slot, expected_positions=[46, 47, 48, 49],
                       actual_rows=actual_rows, query_starts=starts, owners=owners)
        path = root / f"dictionary-geometry-rejected-rank-{packet['rank']}-step-{step:03}.json"
        if not path.exists():
            with path.open("x") as stream:
                json.dump(receipt, stream)
        raise ValueError("held-out event packet geometry differs from stock admission")""")
elif len(sys.argv) == 5 and sys.argv[3] in ("--dictionary-ple-apply", "--coalescing-ple-apply"):
    coalescing = sys.argv[3] == "--coalescing-ple-apply"
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    manifest = (plan / "ple1-reference.json").read_bytes()
    if len(manifest) > 8192:
        raise ValueError("oversized PLE reference manifest")
    cells = json.loads(manifest)
    payloads = {"ple1-reference.manifest": manifest,
                "ple1-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"ple1-rank-{rank}.raw"
        raw = (plan / name).read_bytes()
        if len(raw) != 4 * 10240 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("PLE staged rows failed their certificate")
        payloads[name] = raw
    for name, payload in payloads.items():
        file = directory / name
        file.write_bytes(payload)
        file.chmod(0o600)
        records.append(file)
    allowlist_end = '"gdn0-exact-rank-1.seal"' if coalescing else '"hc0-rank-1.raw"'
    edit("gate/run_resident_panels.py", allowlist_end + '}:',
         allowlist_end + ', "ple1-reference.manifest", "ple1-reference.seal", "ple1-rank-0.raw", "ple1-rank-1.raw"}:')
    anchor = "def observe_target_verifier("
    edit("gate/radiance_grouped_observer.py", anchor, """def apply_dictionary_ple(inputs, weight, output):
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return output
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None:
        return output
    import torch
    from successor_gdn_staged_holdout import digest

    rank, step, rows = (packet[k] for k in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    manifest = (root / "ple1-reference.manifest").read_bytes()
    if len(manifest) > 8192 or hashlib.sha256(manifest).hexdigest() != (root / "ple1-reference.seal").read_text():
        raise ValueError("PLE causal manifest failed authentication")
    cell = json.loads(manifest)[str(rank)]
    ids = _PACKET_ARENA[step, 0, start:stop].tolist()
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    witness = dict(positions=[46, 47, 48, 49], input_hmac=_token_hmac(key, ids),
                   proposal_hmac=packet["proposal_hmac"][slot], seed_hmac=_token_hmac(key, ids[:1]))
    if (witness != cell["witness"] or stop - start != 4 or inputs.shape != (rows, 2048)
            or weight.shape != (10240, 2048) or output.shape != (rows, 10240)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))
            or digest(inputs[start:stop]) != cell["input_sha256"] or digest(weight) != cell["weight_sha256"]
            or digest(output[start:stop]) != cell["stock_by_step"][str(step)]):
        raise ValueError("PLE causal operand, stock result, or witness changed")
    raw = (root / f"ple1-rank-{rank}.raw").read_bytes()
    if len(raw) != 4 * 10240 * 2 or hashlib.sha256(raw).hexdigest() != cell["exact_sha256"]:
        raise ValueError("PLE exact packed rows failed authentication")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 10240)
    effective = output.clone()
    effective[start:stop].copy_(exact.to(output.device))
    if not torch.equal(effective[:start], output[:start]) or not torch.equal(effective[stop:], output[stop:]):
        raise ValueError("PLE causal intervention changed a peer")
    receipt = dict(rank=rank, step=step, slot=slot, rows=rows, positions=[46, 47, 48, 49],
                   exact_sha256=cell["exact_sha256"], peers_exact=True,
                   effective_sha256=digest(effective[start:stop]))
    with (root / f"dictionary-ple-causal-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(receipt, stream)
    return effective


""" + anchor)
    if coalescing:
        edit("gate/radiance_grouped_observer.py",
             'witness = dict(positions=[46, 47, 48, 49], input_hmac=_token_hmac(key, ids),',
             'witness = dict(positions=[32, 33, 34, 35], input_hmac=_token_hmac(key, ids),')
        edit("gate/radiance_grouped_observer.py",
             'receipt = dict(rank=rank, step=step, slot=slot, rows=rows, positions=[46, 47, 48, 49],',
             'receipt = dict(rank=rank, step=step, slot=slot, rows=rows, positions=[32, 33, 34, 35],')
    anchor = "            capture_dictionary_ple(embeddings, self.kv_proj.weight, kv)"
    edit("target/ple_layer.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_ple

            kv = apply_dictionary_ple(embeddings, self.kv_proj.weight, kv)
            observe_target_layer("ple1.effective_kv", kv)""")
elif sys.argv[3:] in (["--dictionary-ple-capture"], ["--coalescing-ple-capture"]):
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_target_verifier("
    edit(path, anchor, """_DICTIONARY_PLE_FRAMES = {}


def capture_dictionary_ple(inputs, weight, output):
    global _PROJECTION_REFERENCE_BYTES
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    if (inputs.shape != (rows, 2048) or output.shape != (rows, 10240)
            or weight.shape != (10240, 2048) or not weight.is_contiguous()
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))):
        raise ValueError("unexpected C# PLE K/V descriptor")
    source, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (source, stock))
    name = f"kv-{step:03}"
    if (name in _DICTIONARY_PLE_FRAMES
            or _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2):
        raise ValueError("C# PLE K/V capture exceeded scope")
    _PROJECTION_REFERENCE_BYTES += size
    record = dict(rank=rank, step=step, rows=rows, focal_start=start, owner=packet["owners"][slot])
    _DICTIONARY_PLE_FRAMES[name] = (record, source.detach().clone(), stock.detach().clone(), weight.detach())


""" + anchor)
    anchor = "    _drain_gdn_entries(root)"
    edit(path, anchor, anchor + """
    if (root / "target-heldout-event").is_file():
        _drain_successor_projection_frames(
            root, "heldout-ple1", _DICTIONARY_PLE_FRAMES, {"kv-001", "kv-007", "kv-011", "kv-015"},
        )""")
    if sys.argv[3] == "--coalescing-ple-capture":
        edit(path, '{"kv-001", "kv-007", "kv-011", "kv-015"}',
             '{"kv-003", "kv-006", "kv-012", "kv-021"}')
    anchor = '            observe_target_layer("ple1.packed_kv", kv)'
    edit("target/ple_layer.py", anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_ple

            capture_dictionary_ple(embeddings, self.kv_proj.weight, kv)""")
elif sys.argv[3:] in (["--dictionary-block-one-frontier"], ["--coalescing-block-one-frontier"]):
    path = "gate/radiance_grouped_observer.py"
    edit(path, 'site.startswith(("successor.layer0.", "gdn0."))',
         'site.startswith(("successor.layer0.", "gdn0.", "ple1.", "layer1.", "gdn1.", "hc1."))')
    anchor = 'def captures_layer1_boundary():\n    directory = _observer_directory()'
    edit(path, anchor, anchor + """
    if directory and (Path(directory) / "target-heldout-event").is_file():
        return _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None""")
    path = "target/ple_layer.py"
    anchor = "            capture_ple1_operands(embeddings, self.kv_proj.weight, kv)"
    edit(path, anchor, '            observe_target_layer("ple1.packed_kv", kv)\n' + anchor)
    path = "target/qwen4-model.py"
    anchor = "        attn_hc = self.attn_hyper_connection\n        if self.ple is not None:"
    edit(path, anchor, """        if self.layer_idx == 1:
            observe_target_layer("layer1.carried_residual", hidden_states)
            if prev_block_output is not None and prev_injection is not None:
                observe_target_layer("layer1.carried_block", prev_block_output)
                observe_target_layer("layer1.carried_injection", prev_injection)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] == "--stock-dictionary-hc-apply":
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    manifest = (plan / "hc0-reference.json").read_bytes()
    if len(manifest) > 8192:
        raise ValueError("oversized HC reference manifest")
    cells = json.loads(manifest)
    payloads = {"hc0-reference.manifest": manifest,
                "hc0-reference.seal": hashlib.sha256(manifest).hexdigest().encode()}
    for rank in (0, 1):
        name = f"hc0-rank-{rank}.raw"
        raw = (plan / name).read_bytes()
        if len(raw) != 4 * 272 * 2 or hashlib.sha256(raw).hexdigest() != cells[str(rank)]["exact_sha256"]:
            raise ValueError("HC staged rows failed their certificate")
        payloads[name] = raw
    for name, payload in payloads.items():
        file = directory / name
        file.write_bytes(payload)
        file.chmod(0o600)
        records.append(file)
    edit("gate/run_resident_panels.py", '"gdn0-exact.seal"}:',
         '"gdn0-exact.seal", "hc0-reference.manifest", "hc0-reference.seal", "hc0-rank-0.raw", "hc0-rank-1.raw"}:')
    anchor = "def observe_target_verifier("
    edit("gate/radiance_grouped_observer.py", anchor, HC_CAUSAL_OBSERVER + anchor)
    anchor = "                capture_dictionary_hc(xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)"
    edit("target/hyperconnection.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_hc

                down_and_injection = apply_dictionary_hc(xn, self.input_mix_weight_down_block_inject.weight,
                                                         down_and_injection)
                observe_target_layer("successor.layer0.mlp.down_effective", down_and_injection)""")
elif sys.argv[3:] == ["--stock-dictionary-hc-capture"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def observe_target_verifier("
    edit(path, anchor, """_DICTIONARY_HC_FRAMES = {}


def capture_dictionary_hc(inputs, weight, output):
    global _PROJECTION_REFERENCE_BYTES
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    rank, step, rows = (packet[key] for key in ("rank", "step", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    if (inputs.shape != (rows, 8192) or output.shape != (rows, 272)
            or weight.shape != (272, 8192) or not weight.is_contiguous()
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))):
        raise ValueError("unexpected C# MLP HyperConnection descriptor")
    source, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (source, stock))
    name = f"down-{step:03}"
    if (name in _DICTIONARY_HC_FRAMES
            or _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2):
        raise ValueError("C# MLP HyperConnection capture exceeded scope")
    _PROJECTION_REFERENCE_BYTES += size
    record = dict(rank=rank, step=step, rows=rows, focal_start=start, owner=packet["owners"][slot])
    _DICTIONARY_HC_FRAMES[name] = (record, source.detach().clone(), stock.detach().clone(), weight.detach())


""" + anchor)
    anchor = "    _drain_gdn_entries(root)"
    edit(path, anchor, anchor + """
    if (root / "target-heldout-event").is_file():
        _drain_successor_projection_frames(
            root, "heldout-hc0-mlp", _DICTIONARY_HC_FRAMES, {"down-001", "down-007", "down-011", "down-015"},
        )""")
    anchor = "            if trace_successor_mlp:\n                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_successor_hc_packed"
    edit("target/hyperconnection.py", anchor, """            if trace_successor_mlp and successor_mlp_layer == 0:
                from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_hc

                observe_target_layer("successor.layer0.mlp.down_packed", down_and_injection)
                capture_dictionary_hc(xn, self.input_mix_weight_down_block_inject.weight, down_and_injection)
""" + anchor)
elif len(sys.argv) == 5 and sys.argv[3] in ("--stock-dictionary-gdn-apply", "--stock-coalescing-gdn-apply"):
    coalescing = sys.argv[3] == "--stock-coalescing-gdn-apply"
    plan = Path(sys.argv[4])
    directory = new / "observer/panel-1"
    prefixes = ("gdn0-exact-rank-0", "gdn0-exact-rank-1") if coalescing else ("gdn0-exact",)
    marker_names = []
    for prefix in prefixes:
        raw = (plan / f"{prefix}.raw").read_bytes()
        manifest = (plan / f"{prefix}.json").read_bytes()
        if (len(raw) != 4 * 2048 * 2 or len(manifest) > 8192
                or hashlib.sha256(raw).hexdigest() != json.loads(manifest)["exact_sha256"]):
            raise ValueError("invalid independently generated GDN output archive")
        for extension, data in (("raw", raw), ("manifest", manifest),
                                ("seal", hashlib.sha256(manifest).hexdigest().encode())):
            name = f"{prefix}.{extension}"
            file = directory / name
            file.write_bytes(data)
            file.chmod(0o600)
            records.append(file)
            marker_names.append(json.dumps(name))
    edit("gate/run_resident_panels.py", '"gdn-entry-enabled"}:',
         '"gdn-entry-enabled", ' + ", ".join(marker_names) + '}:')
    anchor = "def observe_target_verifier("
    edit("gate/radiance_grouped_observer.py", anchor, """def apply_dictionary_gdn_out(inputs, weight, output):
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return output
    root = Path(directory)
    slot = _heldout_event_slot(root, packet)
    if slot is None or packet["rank"] != 0:
        return output
    import torch
    from successor_gdn_staged_holdout import digest

    step, rows = packet["step"], packet["real_rows"]
    start, stop = packet["query_starts"][slot:slot + 2]
    raw_manifest = (root / "gdn0-exact.manifest").read_bytes()
    if len(raw_manifest) > 8192 or hashlib.sha256(raw_manifest).hexdigest() != (root / "gdn0-exact.seal").read_text():
        raise ValueError("GDN causal manifest failed authentication")
    plan = json.loads(raw_manifest)
    ids = _PACKET_ARENA[step, 0, start:stop].tolist()
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    witness = dict(positions=[46, 47, 48, 49], input_hmac=_token_hmac(key, ids),
                   proposal_hmac=packet["proposal_hmac"][slot], seed_hmac=_token_hmac(key, ids[:1]))
    if (witness != plan["witness"] or plan["positions"] != [46, 49]
            or inputs.shape != (rows, 2048) or output.shape != (rows, 2048)
            or weight.shape != (2048, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, output, weight))
            or digest(inputs[start:stop]) != plan["input_sha256"]
            or digest(weight) != plan["weight_sha256"]
            or digest(output[start:stop]) != plan["stock_by_step"][str(step)]):
        raise ValueError("GDN causal operand, stock result, or witness changed")
    raw = (root / "gdn0-exact.raw").read_bytes()
    if len(raw) != 4 * 2048 * 2 or hashlib.sha256(raw).hexdigest() != plan["exact_sha256"]:
        raise ValueError("independent GDN rows failed authentication")
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(4, 2048).to(output.device)
    effective = output.clone()
    effective[start].copy_(exact[0])
    effective[start + 3].copy_(exact[3])
    if (not torch.equal(effective[:start], output[:start])
            or not torch.equal(effective[start + 1:start + 3], output[start + 1:start + 3])
            or not torch.equal(effective[stop:], output[stop:])):
        raise ValueError("GDN causal intervention changed an unrelated row")
    record = dict(rank=0, step=step, slot=slot, rows=rows, positions=[46, 49],
                  exact_sha256=plan["exact_sha256"], unchanged_rows_exact=True,
                  effective_sha256=digest(effective[start:stop]))
    with (root / f"dictionary-gdn-causal-step-{step:03}.json").open("x") as stream:
        json.dump(record, stream)
    return effective


""" + anchor)
    if coalescing:
        path = "gate/radiance_grouped_observer.py"
        edit(path, 'if slot is None or packet["rank"] != 0:\n        return output\n    import torch\n    from successor_gdn_staged_holdout import digest',
             'if slot is None:\n        return output\n    import torch\n    from successor_gdn_staged_holdout import digest')
        edit(path, '    raw_manifest = (root / "gdn0-exact.manifest").read_bytes()',
             '    prefix = f"gdn0-exact-rank-{packet[\'rank\']}"\n'
             '    raw_manifest = (root / f"{prefix}.manifest").read_bytes()')
        edit(path, '(root / "gdn0-exact.seal").read_text()', '(root / f"{prefix}.seal").read_text()')
        edit(path, '(root / "gdn0-exact.raw").read_bytes()', '(root / f"{prefix}.raw").read_bytes()')
        edit(path, 'witness = dict(positions=[46, 47, 48, 49], input_hmac=_token_hmac(key, ids),',
             'witness = dict(positions=[32, 33, 34, 35], input_hmac=_token_hmac(key, ids),')
        edit(path, 'plan["positions"] != [46, 49]', 'plan["positions"] != [32, 33, 34, 35]')
        edit(path, '    effective[start].copy_(exact[0])\n    effective[start + 3].copy_(exact[3])\n    if (not torch.equal(effective[:start], output[:start])\n            or not torch.equal(effective[start + 1:start + 3], output[start + 1:start + 3])\n            or not torch.equal(effective[stop:], output[stop:])):',
             "    effective[start:stop].copy_(exact)\n"
             "    if not torch.equal(effective[:start], output[:start]) or not torch.equal(effective[stop:], output[stop:]):")
        edit(path, 'record = dict(rank=0, step=step, slot=slot, rows=rows, positions=[46, 49],',
             'record = dict(rank=packet["rank"], step=step, slot=slot, rows=rows, positions=[32, 33, 34, 35],')
        edit(path, 'f"dictionary-gdn-causal-step-{step:03}.json"',
             'f"coalescing-gdn-causal-rank-{packet[\'rank\']}-step-{step:03}.json"')
    anchor = '                capture_dictionary_gdn_out(input_parallel, self.weight, output_parallel)'
    edit("target/linear.py", anchor, anchor + """
                from vllm.v1.worker.gpu.radiance_grouped_observer import apply_dictionary_gdn_out

                output_parallel = apply_dictionary_gdn_out(input_parallel, self.weight, output_parallel)
                observe_target_layer("gdn0.out_effective_local", output_parallel)""")
elif sys.argv[3:] in (["--stock-coalescing-trace"], ["--stock-coalescing-frontier"],
                      ["--stock-coalescing-gdn-out"]):
    path = "gate/radiance_grouped_observer.py"
    edit(path, "slots = {1: (0, 4), 7: (0, 8), 11: (1, 8), 15: (0, 4)}",
         "slots = {3: (0, 4), 6: (1, 8), 12: (0, 8), 21: (0, 4)}")
    edit(path, "!= [46, 47, 48, 49]", "!= [32, 33, 34, 35]")
    edit(path, '_ACTIVE_PACKET["step"] in (1, 7, 11, 15)',
         '_ACTIVE_PACKET["step"] in (3, 6, 12, 21)')
    edit("gate/run_resident_panels.py", '*(["--holdout-peer-pair"] if holdout else [])],',
         '*(["--holdout-peer-pair", "--holdout-tasks", "csharp-checked", "csharp-coalesce"]'
         ' if holdout else [])],')
    if sys.argv[3] == "--stock-coalescing-gdn-out":
        edit(path, '{"out-001", "out-007", "out-011", "out-015"}',
             '{"out-003", "out-006", "out-012", "out-021"}')
    elif sys.argv[3] == "--stock-coalescing-frontier":
        edit(path, 'slot is not None and site.endswith(".block") and site.startswith("exit.")',
             'slot is not None and ((site.endswith(".block") and site.startswith("exit."))'
             ' or site.startswith("successor.layer0."))')
    launch = new / "gate/check_qwen4_packaged_stock_mtp.py"
    stock_source = old.with_name("ie026-a12-heldout-stock.TfwJyAZh")
    shutil.copyfile(stock_source / "gate/check_qwen4_packaged_stock_mtp.py", launch)
elif dictionary:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "slots = {3: (0, 4), 6: (1, 8), 10: (0, 8)}",
         "slots = {1: (0, 4), 7: (0, 8), 11: (1, 8), 15: (0, 4)}")
    edit(path, "!= [45, 46, 47, 48]", "!= [46, 47, 48, 49]")
    edit(path, '_ACTIVE_PACKET["step"] in (3, 6, 10)',
         '_ACTIVE_PACKET["step"] in (1, 7, 11, 15)')
    if gdn or sys.argv[3] == "--stock-dictionary-frontier":
        edit(path, 'slot is not None and site.endswith(".block") and site.startswith("exit.")',
             'slot is not None and ((site.endswith(".block") and site.startswith("exit."))'
             ' or site.startswith(("successor.layer0.", "gdn0.")))')
    if gdn:
        marker = new / "observer/panel-1/gdn-entry-enabled"
        marker.touch()
        records.append(marker)
        edit("gate/run_resident_panels.py", '"target-heldout-event"}:', '"target-heldout-event", "gdn-entry-enabled"}:')
        edit(path, "    if successor_only:\n        focal = packet", """    if (root / "target-heldout-event").is_file():
        focal = _heldout_event_slot(root, packet)
        if focal is None:
            return
        focal_computed = packet["computed_tokens_host"][focal]
    elif successor_only:
        focal = packet""")
        path = "target/qwen_gdn_linear_attn.py"
        source = (new / path).read_text()
        anchor = "self.prefix.endswith(('.layers.2.linear_attn', '.layers.4.linear_attn',"
        if source.count(anchor) != 3:
            raise ValueError("unexpected layer-zero GDN observer anchors")
        source = source.replace(anchor, "self.prefix.endswith(('.layers.0.linear_attn', '.layers.2.linear_attn', '.layers.4.linear_attn',")
        anchor = '            site_prefix = "gdn4." if self.prefix.endswith(".layers.4.linear_attn") else "gdn."'
        if source.count(anchor) != 2:
            raise ValueError("unexpected GDN observer site anchors")
        source = source.replace(anchor, anchor + '\n            if self.prefix.endswith(".layers.0.linear_attn"):\n                site_prefix = "gdn0."')
        compile(source, path, "exec")
        (new / path).write_text(source)
        edit(path, "        trace_norm = self.prefix.endswith", """        trace_block_zero = self.prefix.endswith(".layers.0.linear_attn")
        if trace_block_zero:
            observe_target_layer("gdn0.norm_input", core_attn_out)
        trace_norm = self.prefix.endswith""")
        edit(path, "        return output\n\n    def forward_hip(\n        self,\n        hidden_states: torch.Tensor,",
             """        if trace_block_zero:
            observe_target_layer("gdn0.projection_out", output)
        return output

    def forward_hip(
        self,
        hidden_states: torch.Tensor,""")
        anchor = "            projected_states_ba = projected_states_ba.view(num_tokens, -1)"
        edit(path, anchor, anchor + """
            if self.prefix.endswith(".layers.0.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer("gdn0.qkvz_raw", projected_states_qkvz)
                observe_target_layer("gdn0.ba_raw", projected_states_ba)
""")
        anchor = "        use_fused_gdn_spec_decode = (\n            self.enable_fused_gdn_spec_decode"
        edit(path, anchor, """        if self.prefix.endswith(".layers.0.linear_attn"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("gdn0.qkvz_raw", mixed_qkvz)
            observe_target_layer("gdn0.ba_raw", ba)
""" + anchor)
        if gdn_out:
            path = "gate/radiance_grouped_observer.py"
            anchor = "def observe_target_verifier("
            edit(path, anchor, """_DICTIONARY_GDN_OUT_FRAMES = {}


def capture_dictionary_gdn_out(inputs, weight, output):
    global _PROJECTION_REFERENCE_BYTES
    directory = _observer_directory()
    packet = _ACTIVE_PACKET
    if not directory:
        return
    slot = _heldout_event_slot(Path(directory), packet)
    if slot is None:
        return
    import torch

    step, rank, rows = (packet[key] for key in ("step", "rank", "real_rows"))
    start, stop = packet["query_starts"][slot:slot + 2]
    if (inputs.shape != (rows, 2048) or output.shape != (rows, 2048)
            or weight.shape != (2048, 2048) or not weight.is_contiguous()
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, output, weight))):
        raise ValueError("stock layer-zero GDN output projection descriptor changed")
    source, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (source, stock))
    name = f"out-{step:03}"
    if (name in _DICTIONARY_GDN_OUT_FRAMES
            or _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2):
        raise ValueError("stock layer-zero GDN output capture exceeded scope")
    _PROJECTION_REFERENCE_BYTES += size
    record = dict(rank=rank, step=step, rows=rows, focal_start=start, owner=packet["owners"][slot])
    _DICTIONARY_GDN_OUT_FRAMES[name] = (record, source.detach().clone(), stock.detach().clone(), weight.detach())


""" + anchor)
            anchor = "    _drain_gdn_entries(root)"
            edit(path, anchor, anchor + """
    if (root / "target-heldout-event").is_file():
        _drain_successor_projection_frames(
            root, "heldout-gdn0", _DICTIONARY_GDN_OUT_FRAMES, {"out-001", "out-007", "out-011", "out-015"},
        )""")
            path = "target/linear.py"
            anchor = '        trace_gdn_eight = self.prefix.endswith(".layers.8.linear_attn.out_proj")'
            edit(path, anchor, """        trace_dictionary_gdn = self.prefix.endswith(".layers.0.linear_attn.out_proj")
        if trace_dictionary_gdn:
            from vllm.v1.worker.gpu.radiance_grouped_observer import capture_dictionary_gdn_out, observe_target_layer

            observe_target_layer("gdn0.projection_input", input_parallel)
            observe_target_layer("gdn0.out_local", output_parallel)
            if bias_ is None and self.bias is None:
                capture_dictionary_gdn_out(input_parallel, self.weight, output_parallel)
""" + anchor)
            anchor = '        if trace_gdn_eight:\n            observe_target_layer("gdn8.out_reduced", output)'
            edit(path, anchor, """        if trace_dictionary_gdn:
            observe_target_layer("gdn0.out_reduced", output)
""" + anchor)
elif certificate is None or sys.argv[3:] == ["--dictionary-final-head-operands"]:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def captures_final_mixer_boundary():\n    directory = _observer_directory()"
    edit(path, anchor, anchor + """
    if directory and (Path(directory) / "target-heldout-event").is_file():
        return _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None""")
    if sys.argv[3:] == ["--dictionary-final-head-operands"]:
        edit(path, '"qsa39.", "layer39.", "exit.38."))):',
             '"qsa39.", "layer39.", "exit.38.", "final.", "lm-head."))):')
    else:
        edit(path, 'or site.startswith(("layer7.", "qsa7.", "successor.layer7.",',
             'or site.startswith(("final.", "lm-head.", "layer7.", "qsa7.", "successor.layer7.",')
    anchor = '    marker = root / "target-verifier-successor-final-trace"\n    if marker.is_file() and _SUCCESSOR_PACKET is not None and ('
    edit(path, anchor, '''    if (root / "target-heldout-event").is_file():
        slot = _heldout_event_slot(root, packet)
        if slot is None:
            return processor(head, hidden)
        if (packet["query_starts"] != packet["logit_offsets"]
                or hidden.shape != (packet["real_rows"], 2048)):
            raise ValueError("held-out head row selection changed")
        token = _TARGET_LM_HEAD.set(True)
        try:
            return processor(head, hidden)
        finally:
            _TARGET_LM_HEAD.reset(token)
''' + anchor)
    edit(path, "def observe_local_target_logits(hidden, logits, weight):",
         "_HELDOUT_HEAD_WEIGHT_SHA256 = None\n\n\ndef observe_local_target_logits(hidden, logits, weight):")
    anchor = '    directory = Path(_observer_directory())\n    marker = directory / "target-verifier-successor-final-trace"'
    edit(path, anchor, '''    directory = Path(_observer_directory())
    if (directory / "target-heldout-event").is_file():
        global _HELDOUT_HEAD_WEIGHT_SHA256
        import torch

        packet = _ACTIVE_PACKET
        slot = _heldout_event_slot(directory, packet)
        start, stop = packet["query_starts"][slot:slot + 2]
        if (logits.shape != (packet["real_rows"], 124160)
                or weight.shape != (124160, 2048)
                or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
                or logits.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("held-out stock head descriptor changed")
        if _HELDOUT_HEAD_WEIGHT_SHA256 is None:
            weight_digest = hashlib.sha256()
            for chunk in weight.detach().split(1024):
                weight_digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
            _HELDOUT_HEAD_WEIGHT_SHA256 = weight_digest.hexdigest()
        observe_target_layer("lm-head.hidden", hidden)
        observe_target_layer("lm-head.local", logits)
        payload = {"hidden": hidden[start:stop].detach().cpu().contiguous(),
                   "local": logits[start:stop].detach().cpu().contiguous(),
                   "weight_sha256": _HELDOUT_HEAD_WEIGHT_SHA256}
        step, rank = packet["step"], packet["rank"]
        with open(directory / f"heldout-lm-head-rank-{rank}-step-{step:03}.pt",
                  "xb", opener=_open_private_capture) as stream:
            torch.save(payload, stream)
        return logits
    marker = directory / "target-verifier-successor-final-trace"''')
else:
    path = "gate/radiance_grouped_observer.py"
    anchor = '''            torch.save(payload, stream)
        return logits
    marker = directory / "target-verifier-successor-final-trace"'''
    edit(path, anchor, '''            torch.save(payload, stream)
        from successor_gdn_staged_holdout import digest
        from successor_vocabulary_staged import project_focal

        raw = (directory / "heldout-vocabulary-reference.seal").read_bytes()
        seal = (directory / "target-heldout-vocabulary-apply").read_text().strip()
        if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != seal:
            raise ValueError("held-out vocabulary reference failed authentication")
        cell = json.loads(raw)[str(rank)]
        focal = hidden[start:stop]
        if (digest(focal) != cell["input_sha256"]
                or _HELDOUT_HEAD_WEIGHT_SHA256 != cell["weight_sha256"]
                or digest(logits[start:stop]) != cell["stock_by_step"][str(step)]):
            raise ValueError("held-out vocabulary operands or stock output diverged")
        exact, timing = project_focal(focal, weight)
        if logits.dtype != exact.dtype or digest(exact) != cell["reference_sha256"]:
            raise ValueError("live held-out vocabulary result diverged from independent reference")
        updated = logits.clone()
        updated[start:stop].copy_(exact)
        if not torch.equal(updated[:start], logits[:start]) or not torch.equal(updated[stop:], logits[stop:]):
            raise ValueError("held-out vocabulary substitution changed peer rows")
        receipt = dict(rank=rank, step=step, slot=slot, rows=packet["real_rows"],
                       output_sha256=digest(exact), peers_exact=True, **timing)
        with (directory / f"heldout-vocabulary-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:
            json.dump(receipt, stream)
        return updated
    marker = directory / "target-verifier-successor-final-trace"''')
    if '"writer-qsa39-rank1.seal",' in (new / "gate/run_resident_panels.py").read_text():
        anchor = '"writer-qsa39-rank1.seal",'
        edit("gate/run_resident_panels.py", anchor,
             anchor + ' "heldout-vocabulary-reference.seal", "target-heldout-vocabulary-apply",')
    else:
        edit("gate/run_resident_panels.py", '"heldout-shared-family-weights.seal"}',
             '"heldout-shared-family-weights.seal", "heldout-vocabulary-reference.seal", "target-heldout-vocabulary-apply"}')
    report = json.loads(certificate.read_text())
    cells = {}
    for rank, arm in report["ranks"].items():
        arithmetic = arm["head_arithmetic"]
        cells[rank] = {key: arithmetic[key] for key in ("input_sha256", "weight_sha256", "reference_sha256")}
        cells[rank]["stock_by_step"] = {str(frame["step"]): frame["stock_sha256"] for frame in arithmetic["frames"]}
    directory = new / "observer/panel-1"
    payload = json.dumps(cells, sort_keys=True).encode()
    reference = directory / "heldout-vocabulary-reference.seal"
    reference.write_bytes(payload)
    seal = directory / "target-heldout-vocabulary-apply"
    seal.write_text(hashlib.sha256(payload).hexdigest() + "\n")
    records.extend((reference, seal))
for relative in ("capture", "admission", "reference"):
    (new / relative).mkdir(exist_ok=True)
(new / "artifacts").symlink_to((old / "artifacts").resolve(strict=True))
for folder, dirs, _ in os.walk(new, followlinks=False):
    for name in dirs:
        directory = Path(folder) / name
        if not directory.is_symlink():
            os.chown(directory, *owner)
with (new / "target/inputs.sha256").open("x") as stream:
    for item in records:
        with item.open("rb") as payload:
            print(f'{hashlib.file_digest(payload, "sha256").hexdigest()}  {item}', file=stream)
