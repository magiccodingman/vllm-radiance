"""Stage the bounded Qwen4 decode observer against the verified packaged sources."""
import argparse
from hashlib import sha256
from pathlib import Path

HC_SHA256 = "b953cdf0288cadef1ae96cce14f22c66bfa6a97e796c61d34f1479d70be02a70"
MODEL_SHA256 = "2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02"
GDN_SHA256 = "29b9a8059499896afac61d805905fa3c2527ae0d786a06ec293301c94631c59d"


def replace_once(text, source, target):
    if text.count(source) != 1:
        raise ValueError(f"expected one observer site: {source!r}")
    return text.replace(source, target, 1)


def stage_model(model, observer="ie026_qwen4_decode_boundary"):
    if sha256(model.encode()).hexdigest() != MODEL_SHA256:
        raise ValueError("Qwen4 model source differs from the packaged witness")
    model = replace_once(model, "        attn_hc = self.attn_hyper_connection\n",
                         f"""        from {observer} import observe

        observe(self.layer_idx, "entry", hidden_states, positions, self.use_hc_sequence_parallel)
        attn_hc = self.attn_hyper_connection
""")
    model = replace_once(model, '        if aux_taps is not None:\n',
                         '''        observe(self.layer_idx, "attention-input", block_input, positions, self.use_hc_sequence_parallel)
        if aux_taps is not None:
''')
    model = replace_once(model, '        mlp_hc = self.mlp_hyper_connection\n',
                         '''        observe(self.layer_idx, "attention-output", attn_out, positions, self.use_hc_sequence_parallel)
        mlp_hc = self.mlp_hyper_connection
''')
    model = replace_once(model, "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n",
                         """        observe(self.layer_idx, "mlp-hc-residual", hidden_states, positions, self.use_hc_sequence_parallel)
        observe(self.layer_idx, "mlp-hc-injection", injection, positions, self.use_hc_sequence_parallel)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
""")
    model = replace_once(model, "        if self.use_sequence_parallel:\n            # MoE consumes local tokens",
                         """        observe(self.layer_idx, "mlp-input", block_input, positions, self.use_hc_sequence_parallel)
        if self.use_sequence_parallel:
            # MoE consumes local tokens""")
    model = replace_once(model, "        return hidden_states, mlp_out, injection\n",
                         '''        observe(self.layer_idx, "mlp-output", mlp_out, positions, self.use_hc_sequence_parallel)
        return hidden_states, mlp_out, injection
''')
    return model


def stage(model, runner):
    model = stage_model(model)
    runner = replace_once(runner, "        with (projection_scope(input_batch, batch_desc.cg_mode.name),",
                          """        from ie026_qwen4_decode_boundary import before_forward, after_forward

        witness = before_forward(input_batch, batch_desc.cg_mode.name)
        with (projection_scope(input_batch, batch_desc.cg_mode.name),""")
    runner = replace_once(runner, "            log_layer_backends(self.model, self.vllm_config.model_config)\n",
                          """            from ie026_qwen4_decode_boundary import init_word_control

            init_word_control(self.device)
            log_layer_backends(self.model, self.vllm_config.model_config)
""")
    runner = replace_once(runner, "        self.kv_connector.finish_forward()\n",
                          """        after_forward(witness)
        self.kv_connector.finish_forward()
""")
    return model, runner


def stage_gdn(gdn):
    if sha256(gdn.encode()).hexdigest() != GDN_SHA256:
        raise ValueError("GDN model source differs from the packaged witness")
    from_probe = "from ie026_qwen4_prefill_boundary import gdn_tap"
    for anchor, observations in (
        ("        core_attn_out = self.norm(core_attn_out, z)\n",
         (("core", "core_attn_out"), ("gate-z", "z"))),
        ("            projected_states_qkvz = projected_states_qkvz.view(num_tokens, -1)\n",
         (("input", "hidden_states"), ("qkvz", "projected_states_qkvz"), ("ba", "projected_states_ba"))),
        ("        use_fused_gdn_spec_decode = (\n",
         (("input", "hidden_states"), ("qkvz", "mixed_qkvz"), ("ba", "ba"))),
        ("        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)\n",
         ()),
    ):
        indent = anchor[:len(anchor) - len(anchor.lstrip())]
        calls = [f"{indent}{from_probe}\n"]
        calls.extend(f'{indent}gdn_tap(self.prefix, "{name}", {value})\n' for name, value in observations)
        if not observations:
            calls.append(f'{indent}if mixed_qkv_non_spec is not None:\n')
            calls.append(f'{indent}    gdn_tap(self.prefix, "post-conv", mixed_qkv_non_spec)\n')
        gdn = replace_once(gdn, anchor, "".join(calls) + anchor)
    output_projection = "        output, _ = self.out_proj(core_attn_out.flatten(-2))\n"
    norm = "        core_attn_out = self.norm(core_attn_out, z)\n"
    gdn = replace_once(gdn, norm + output_projection,
                       norm + '        gdn_tap(self.prefix, "normalized", core_attn_out)\n' + output_projection)
    return gdn


def stage_hc(model, hc):
    if sha256(hc.encode()).hexdigest() != HC_SHA256:
        raise ValueError("HyperConnection source differs from the packaged witness")
    model = replace_once(model, '        mlp_hc = self.mlp_hyper_connection\n',
                         """        mlp_hc = self.mlp_hyper_connection
        if self.layer_idx == 0:
            mlp_hc.ie026_decode_positions = positions
""")
    i = hc.index("    def combine_and_mix(")
    j = hc.index("    def combine(", i)
    body = hc[i:j]
    body = replace_once(body, "        if (\n",
                        """        from ie026_qwen4_decode_boundary import apply_word_control, observe

        observed_positions = getattr(self, "ie026_decode_positions", None)
        if (
""")
    body = replace_once(body, "            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(\n",
                        """            if observed_positions is not None:
                raise ValueError("HC internal observer requires the decomposed route")
            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(
""")
    for anchor, stages in (
        ("        if self.use_combine:\n", (("hc-combined", "hidden_states"), ("hc-normalized", "xn"))),
        ("        lowrank = hc_silu", (("hc-down", "lowrank"),)),
        ("        if _RADIANCE_QWEN4_INVARIANT_KV", (("hc-silu", "lowrank"),)),
        ("        block_input = hc_gate_mix", (("hc-up", "gate"),)),
    ):
        prefix = "        if observed_positions is not None:\n"
        for name, value in stages:
            prefix += f'            observe(0, "{name}", {value}, observed_positions, False)\n'
        if stages[0][0] == "hc-down":
            prefix += "            apply_word_control(xn, lowrank)\n"
        body = replace_once(body, anchor, prefix + anchor)
    return model, hc[:i] + body + hc[j:]



def stage_attention_mix_history(model, hc):
    """Add observation only to layer-zero attention's decomposed mix."""
    if sha256(hc.encode()).hexdigest() != HC_SHA256:
        raise ValueError("HyperConnection source differs from the packaged witness")
    mix_call = "            hidden_states, block_input, injection = attn_hc.mix(hidden_states)\n"
    model = replace_once(model, mix_call, """            if self.layer_idx == 0:
                hidden_states, block_input, injection = attn_hc.mix(
                    hidden_states, history_positions=positions)
            else:
                hidden_states, block_input, injection = attn_hc.mix(hidden_states)
""")
    start = hc.index("    def mix(")
    stop = hc.index("    def combine_and_mix(", start)
    body = replace_once(
        hc[start:stop], "        self, hidden_states: torch.Tensor\n",
        "        self, hidden_states: torch.Tensor, *, history_positions=None\n",
    )
    for anchor, stage, tensor in (
        ("        if self.use_combine:\n", "hc-normalized", "xn"),
        ("        lowrank = hc_silu", "hc-down", "lowrank"),
        ("        if _RADIANCE_QWEN4_INVARIANT_KV:", "hc-silu", "lowrank"),
        ("        block_input = hc_gate_mix", "hc-up", "gate"),
    ):
        intervention = ""
        if stage == "hc-up":
            intervention = (
                "            from ie026_qwen4_prefill_boundary import intervene_attention_mix\n"
                "            intervene_attention_mix(lowrank, gate, history_positions)\n"
            )
        body = replace_once(body, anchor, (
            "        if history_positions is not None:\n"
            "            from ie026_qwen4_prefill_boundary import observe_mix_history\n"
            f'            observe_mix_history("{stage}", {tensor}, history_positions)\n'
            + intervention + anchor
        ))
    return model, hc[:start] + body + hc[stop:]


def stage_layer1_ple_bridge(model):
    """Trace the executed layer-one bridge without changing its routing."""
    for anchor, taps in (
        ("        attn_hc = self.attn_hyper_connection\n",
         (("entry", "hidden_states"), ("pending-output", "prev_block_output"),
          ("pending-injection", "prev_injection"))),
        ("            if input_ids is None or query_start_loc is None or ngram_context is None:\n",
         (("post-combine", "hidden_states"),)),
        ("        # Fuse a pending combine with this HC module's mix when possible.\n",
         (("post-ple", "hidden_states"),)),
        ('        observe(self.layer_idx, "attention-input", block_input, positions, self.use_hc_sequence_parallel)\n',
         (("attention-input", "block_input"),)),
        ('        observe(self.layer_idx, "attention-output", attn_out, positions, self.use_hc_sequence_parallel)\n',
         (("attention-output", "attn_out"),)),
    ):
        indent = anchor[:len(anchor) - len(anchor.lstrip())]
        stage = f"{indent}if self.layer_idx == 1:\n"
        stage += f"{indent}    from ie026_qwen4_prefill_boundary import observe_ple_bridge\n"
        for name, value in taps:
            stage += (f'{indent}    observe_ple_bridge("{name}", {value}, positions, '
                      "self.use_hc_sequence_parallel)\n")
        model = replace_once(model, anchor, stage + anchor)
    return model


def stage_layer0_mlp_mix(model, hc):
    """Add passive taps to the actual layer-zero MLP HyperConnection route."""
    anchor = """        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
"""
    model = replace_once(model, anchor, """        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection,
            mlp_history_positions=positions if self.layer_idx == 0 else None,
        )
""")
    start = hc.index("    def combine_and_mix(")
    stop = hc.index("    def combine(", start)
    body = replace_once(hc[start:stop], "        prev_injection: torch.Tensor,\n",
                        "        prev_injection: torch.Tensor,\n        *, mlp_history_positions=None,\n")
    for anchor, indent, stages in (
        ("            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(\n", 12,
         (("fused-route", "hidden_states"),)),
        ("        if self.use_combine:\n", 8,
         (("combined", "hidden_states"), ("normalized", "xn"))),
        ("        lowrank = hc_silu", 8, (("down", "lowrank"),)),
        ("        if _RADIANCE_QWEN4_INVARIANT_KV:", 8, (("silu", "lowrank"),)),
        ("        block_input = hc_gate_mix", 8, (("up", "gate"),)),
        ("        return hidden_states, block_input, injection\n", 8, (("output", "block_input"),)),
    ):
        space = " " * indent
        taps = f"{space}if mlp_history_positions is not None:\n"
        taps += f"{space}    from ie026_qwen4_prefill_boundary import observe_mlp_mix_history\n"
        for name, value in stages:
            taps += f'{space}    observe_mlp_mix_history("{name}", {value}, mlp_history_positions)\n'
        body = replace_once(body, anchor, taps + anchor)
    return model, hc[:start] + body + hc[stop:]


def stage_layer0_mlp_mix_intervention(hc):
    """Use the same sealed intervention machinery for the distinct MLP weight."""
    anchor = '            observe_mlp_mix_history("up", gate, mlp_history_positions)\n'
    return replace_once(hc, anchor, anchor + (
        "            from ie026_qwen4_prefill_boundary import intervene_hc_up\n"
        '            intervene_hc_up("mlp", lowrank, gate, mlp_history_positions,\n'
        '                            weight=self.input_mix_weight_up.weight)\n'
    ))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hc-source", type=Path)
    args = parser.parse_args()
    model, runner = stage(args.model.read_text(), args.runner.read_text())
    if args.hc_source:
        model, hc = stage_hc(model, args.hc_source.read_text())
        compile(hc, str(args.hc_source), "exec")
        with (args.output / "hyperconnection.py").open("x") as out:
            out.write(hc)
    compile(model, str(args.model), "exec")
    compile(runner, str(args.runner), "exec")
    with (args.output / "model.py").open("x") as out:
        out.write(model)
    with (args.output / "model_runner.py").open("x") as out:
        out.write(runner)


if __name__ == "__main__":
    main()


def stage_layer0_moe_history(model, qwen3_next):
    """Instrument the shared Qwen3Next forward only for the tagged Qwen4 call."""
    if sha256(qwen3_next.encode()).hexdigest() != "102c7dbd87cb1216b5668db141a9197d46f1c14a2ee57c6570d755bb09d6bc36":
        raise ValueError("MoE observer source differs from the installed image")
    model = replace_once(model, "            mlp_out = self.mlp(block_input)\n",
                         """            if self.layer_idx == 0:
                mlp_out = self.mlp(block_input, moe_history_positions=positions)
            else:
                mlp_out = self.mlp(block_input)
""")
    start = qwen3_next.index("class Qwen3NextSparseMoeBlock")
    stop = qwen3_next.index("\nclass ", start + 1)
    body = qwen3_next[start:stop]
    body = replace_once(body, "        already_sequence_parallel: bool = False,\n",
                        "        already_sequence_parallel: bool = False,\n"
                        "        *, moe_history_positions=None,\n")
    begin = body.index("        replicated_shared_output = (")
    end = body.index("        if self.is_sequence_parallel and not already_sequence_parallel:", begin)
    old = body[begin:end]
    new = "        from ie026_qwen4_prefill_boundary import moe_history_trace\n"
    new += "        with moe_history_trace(self, moe_history_positions) as tap:\n"
    old = replace_once(old, "        if replicated_shared_output is not None:\n",
                       '        tap("experts-output", final_hidden_states)\n'
                       "        if replicated_shared_output is not None:\n")
    new += "".join("    " + line if line.strip() else line for line in old.splitlines(keepends=True))
    new += '            tap("final-output", final_hidden_states)\n\n'
    body = body[:begin] + new + body[end:]
    return model, qwen3_next[:start] + body + qwen3_next[stop:]


def stage_layer1_ple_operations(model, ple):
    """Keep the selected PLE operators unchanged and observe their outputs."""
    if sha256(ple.encode()).hexdigest() != "81c716e0207715a306300babb6c66e49ca49202644fa20d9a43619a953bc0d56":
        raise ValueError("PLE trace source differs from the installed image")
    model = replace_once(model, """            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )
""", """            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
                ple_history_positions=positions if self.layer_idx == 1 else None,
            )
""")
    start = ple.index("class Qwen4ExpPLELayer")
    stop = ple.index("\n\ndef ", ple.index("    def forward(", start))
    body = replace_once(ple[start:stop], "        ngram_context: torch.Tensor,\n",
                        "        ngram_context: torch.Tensor,\n        *, ple_history_positions=None,\n")
    for anchor, stages in (
        ("        embeddings = self.ple_embedding(", (("token-ids", "input_ids"),)),
        ("        embeddings = self.ple_embedding.ngram_embedding.dequantize(", (("lookup", "embeddings"),)),
        ("        kv, _ = self.kv_proj(embeddings)", (("dequantized", "embeddings"),)),
        ("        key, value = kv.split(", (("kv-projection", "kv"),)),
        ("        # The short-conv op", (("gate", "gated_output"), ("conv-input", "conv_input"))),
        ("        return gated_output\n", (("conv-residual-output", "gated_output"),)),
    ):
        taps = "        if ple_history_positions is not None:\n"
        taps += "            from ie026_qwen4_prefill_boundary import observe_ple_operation\n"
        for stage, value in stages:
            weight = ", weight=self.kv_proj.weight" if stage == "kv-projection" else ""
            taps += (f'            observe_ple_operation("{stage}", {value}, ple_history_positions, '
                     f"self.use_sequence_parallel{weight})\n")
        body = replace_once(body, anchor, taps + anchor)
    return model, ple[:start] + body + ple[stop:]



def stage_layer1_ple_intervention(ple):
    """Use the same sealed projection machinery before PLE gate and convolution."""
    anchor = '            observe_ple_operation("kv-projection", kv, ple_history_positions, self.use_sequence_parallel, weight=self.kv_proj.weight)\n'
    return replace_once(ple, anchor, anchor + (
        "            from ie026_qwen4_prefill_boundary import intervene_ple_projection\n"
        "            intervene_ple_projection(embeddings, kv, self.kv_proj.weight, ple_history_positions)\n"
    ))



def stage_layer1_attention_mix(model, hc):
    """Reuse the attention-mix probe without applying layer-zero interventions."""
    old = """            if self.layer_idx == 0:
                hidden_states, block_input, injection = attn_hc.mix(
                    hidden_states, history_positions=positions)
"""
    model = replace_once(model, old, """            if self.layer_idx in (0, 1):
                hidden_states, block_input, injection = attn_hc.mix(
                    hidden_states, history_positions=positions, history_layer=self.layer_idx)
""")
    hc = replace_once(hc, "*, history_positions=None", "*, history_positions=None, history_layer=0")
    for stage, operand in (("hc-normalized", "xn"), ("hc-down", "lowrank"),
                           ("hc-silu", "lowrank"), ("hc-up", "gate")):
        old = f'observe_mix_history("{stage}", {operand}, history_positions)'
        hc = replace_once(hc, old, old[:-1] + ", layer=history_layer)")
    old = "            intervene_attention_mix(lowrank, gate, history_positions)\n"
    hc = replace_once(hc, old, "            if history_layer == 0:\n    " + old)
    return model, hc



def stage_layer1_attention_intervention(hc):
    """Apply a distinct checkpoint plan through the same HC-up diagnostic."""
    anchor = """            if history_layer == 0:
                intervene_attention_mix(lowrank, gate, history_positions)
"""
    return replace_once(hc, anchor, anchor + """            elif history_layer == 1:
                from ie026_qwen4_prefill_boundary import intervene_hc_up
                intervene_hc_up("layer1-attention", lowrank, gate, history_positions,
                                weight=self.input_mix_weight_up.weight)
""")



def stage_layer1_mlp_mix(model, hc):
    """Observe the next MLP scope while retaining the layer-zero correction."""
    old = "            mlp_history_positions=positions if self.layer_idx == 0 else None,\n"
    model = replace_once(model, old,
                         "            mlp_history_positions=positions if self.layer_idx in (0, 1) else None,\n"
                         "            mlp_history_layer=self.layer_idx,\n")
    hc = replace_once(hc, "*, mlp_history_positions=None,", "*, mlp_history_positions=None, mlp_history_layer=0,")
    for stage, value in (("fused-route", "hidden_states"), ("combined", "hidden_states"),
                         ("normalized", "xn"), ("down", "lowrank"), ("silu", "lowrank"),
                         ("up", "gate"), ("output", "block_input")):
        old = f'observe_mlp_mix_history("{stage}", {value}, mlp_history_positions)'
        hc = replace_once(hc, old, old[:-1] + ", layer=mlp_history_layer)")
    old = """            intervene_hc_up("mlp", lowrank, gate, mlp_history_positions,
                            weight=self.input_mix_weight_up.weight)
"""
    hc = replace_once(hc, old, "            if mlp_history_layer == 0:\n" +
                      "".join("    " + line for line in old.splitlines(keepends=True)))
    return model, hc
