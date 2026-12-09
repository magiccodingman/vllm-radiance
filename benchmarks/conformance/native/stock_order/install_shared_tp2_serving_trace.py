"""Attach passive TP2 observations to audited vLLM source anchors."""
from pathlib import Path
import sys


def edit(path, replacements):
    source = path.read_text()
    for anchor, replacement in replacements:
        if source.count(anchor) != 1:
            raise ValueError(f"missing or nonunique TP2 trace anchor in {path.name}: {anchor!r}")
        source = source.replace(anchor, replacement)
    compile(source, str(path), "exec")
    path.write_text(source)


def install(root):
    edit(root / "qwen3_moe.py", [
        ('        activation = out\n', '''        activation = out
        from shared_tp2_serving_trace import snapshot
        layer = 18 if self.gate_up_proj.prefix.endswith(".layers.18.mlp.shared_expert.gate_up_proj") else -1
        snapshot("gate-input", x, layer=layer)
        snapshot("down-input", activation, layer=layer)
'''),
        ('        out = replace(self, "down", activation, out)', '''        snapshot("down-stock", out, layer=layer)
        out = replace(self, "down", activation, out)'''),
        ('            gate = replace(self, "shared-gate", x, gate)', '''            snapshot("gate-stock", gate, layer=layer)
            gate = replace(self, "shared-gate", x, gate)'''),
    ])
    edit(root / "moe_runner.py", [
        ('        # If routed output is already reduced, reduce shared to match.', '''        from shared_tp2_serving_trace import snapshot
        snapshot("shared-before-reduce", shared_output, self, routed_reduced=fused_output_is_reduced)
        snapshot("routed-before-combine", fused_output, self)
        # If routed output is already reduced, reduce shared to match.'''),
        ('        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(', '''        snapshot("shared-after-reduce", shared_output, self)
        shared_output, fused_output = self._maybe_apply_routed_scale_to_output('''),
        ('        result = self._maybe_reduce_final_output(\n            result, og_hidden_dim_post_xform, fused_output_is_reduced\n        )', '''        snapshot("local-combined", result, self,
                 routed_reduced=fused_output_is_reduced,
                 skip_final=self.moe_config.skip_final_all_reduce,
                 sequence_parallel=self.moe_config.is_sequence_parallel)
        result = self._maybe_reduce_final_output(
            result, og_hidden_dim_post_xform, fused_output_is_reduced
        )
        snapshot("final", result, self)'''),
    ])


def install_early_census(root):
    edit(root / "qwen3_moe.py", [
        ('        from shared_tp2_serving_trace import snapshot',
         '        from shared_tp2_serving_trace import shared_layer, snapshot'),
        ('        layer = 18 if self.gate_up_proj.prefix.endswith(".layers.18.mlp.shared_expert.gate_up_proj") else -1',
         '        layer = shared_layer(self.gate_up_proj.prefix)'),
    ])


def install_candidate(root):
    path = root / "qwen3_moe.py"
    line = next((line for line in path.read_text().splitlines()
                 if line in ("        from shared_tp2_serving_trace import snapshot",
                             "        from shared_tp2_serving_trace import shared_layer, snapshot")), None)
    if line is None:
        raise ValueError("missing passive TP2 shared observer")
    edit(path, [
        (line, line.replace("import ", "import replace_down, ", 1)),
        ('        snapshot("down-stock", out, layer=layer)', """        snapshot("down-stock", out, layer=layer)
        out = replace_down(layer, activation, self.down_proj.weight, out)"""),
    ])


def install_decode_graph_journal(root):
    edit(root / "model_runner.py", [
        ('        self.kv_connector.finish_forward()\n\n        if self.is_last_pp_rank:',
         '        from shared_tp2_serving_trace import record_execution\n'
         '        record_execution(input_batch, batch_desc.cg_mode)\n'
         '        self.kv_connector.finish_forward()\n\n        if self.is_last_pp_rank:'),
    ])


def install_smoke_geometry(root):
    edit(root / "model_runner.py", [
        ("        record_execution(input_batch, batch_desc.cg_mode)",
         "        record_execution(input_batch, batch_desc.cg_mode)\n"
         "        if not dummy_run:\n"
         "            from shared_tp2_serving_trace import record_smoke_geometry\n"
         "            record_smoke_geometry(input_batch, batch_desc)"),
    ])


def install_prefill_output(root):
    edit(root / "breakable_cudagraph.py", [
        ("        return output\n\n    def _replay(",
         "        from shared_tp2_serving_trace import record_prefill_output\n"
         "        record_prefill_output('capture', entry, args, kwargs, output, entry.input_addresses)\n"
         "        return output\n\n    def _replay("),
        ("        entry.capture.replay()\n        return entry.output",
         "        entry.capture.replay()\n"
         "        from shared_tp2_serving_trace import record_prefill_output\n"
         "        record_prefill_output('replay', entry, args, kwargs, entry.output,\n"
         "                              self._collect_tensor_addresses(args, kwargs))\n"
         "        return entry.output"),
    ])


def install_prefill_taps(root):
    edit(root / "model.py", [
        ("                hidden_states = self.embed_input_ids(input_ids)\n",
         "                hidden_states = self.embed_input_ids(input_ids)\n"
         "            from shared_tp2_serving_trace import tap_prefill_rows\n"
         "            tap_prefill_rows('embedding', hidden_states)\n"),
        ("            if deepstack_input_embeds is not None and layer_idx < len(\n",
         "            if layer_idx in (0, 1, 3, 19, 39):\n"
         "                from shared_tp2_serving_trace import tap_prefill_rows\n"
         "                tap_prefill_rows(f'layer{layer_idx}-carry', hidden_states)\n"
         "                tap_prefill_rows(f'layer{layer_idx}-block', block_output)\n"
         "            if deepstack_input_embeds is not None and layer_idx < len(\n"),
    ])


def install_prefill_hc_mix(root):
    path = root / "hyperconnection.py"
    source = path.read_text()
    first = source.index("    def mix(\n")
    last = source.index("    def combine_and_mix(\n", first)
    original = source[first:last]
    candidate = original
    replacements = (
        ("        xn = grouped_gemma_rmsnorm(",
         "        from shared_tp2_serving_trace import tap_prefill_norm, tap_prefill_rows\n\n"
         "        trace = self.input_mix_weight_up.prefix.endswith(\n"
         "            '.layers.1.attn_hyper_connection.input_mix_weight_up'\n"
         "        )\n"
         "        if trace:\n"
         "            tap_prefill_rows('hc1-mix-input', hidden_states)\n"
         "        xn = grouped_gemma_rmsnorm("),
        ("        if self.use_combine:",
         "        if trace:\n"
         "            tap_prefill_rows('hc1-mix-norm', xn)\n"
         "            tap_prefill_norm(hidden_states, self.hc_norm.weight, xn,\n"
         "                             self.config.rms_norm_eps, self.hc_count)\n"
         "        if self.use_combine:"),
        ("        lowrank = hc_silu(lowrank, self.hc_count)",
         "        if trace and injection is not None:\n"
         "            tap_prefill_rows('hc1-mix-injection', injection)\n"
         "        if trace:\n"
         "            tap_prefill_rows('hc1-mix-down', lowrank)\n"
         "        lowrank = hc_silu(lowrank, self.hc_count)\n"
         "        if trace:\n"
         "            tap_prefill_rows('hc1-mix-silu', lowrank)"),
        ("        block_input = hc_gate_mix(xn, gate, self.hc_count)",
         "        if trace:\n"
         "            tap_prefill_rows('hc1-mix-up', gate)\n"
         "        block_input = hc_gate_mix(xn, gate, self.hc_count)\n"
         "        if trace:\n"
         "            tap_prefill_rows('hc1-mix-output', block_input)"),
    )
    for anchor, replacement in replacements:
        if candidate.count(anchor) != 1:
            raise ValueError(f"missing or nonunique HC mix trace anchor {anchor!r}")
        candidate = candidate.replace(anchor, replacement)
    edit(path, [(original, candidate)])


def install_prefill_engram(root):
    edit(root / "model.py", [
        ("                prev_block_output = prev_injection = None\n\n"
         "            if input_ids is None or query_start_loc is None or ngram_context is None:",
         "                prev_block_output = prev_injection = None\n\n"
         "            from shared_tp2_serving_trace import tap_prefill_rows\n"
         "            tap_prefill_rows('layer1-post-combine', hidden_states)\n"
         "            if input_ids is None or query_start_loc is None or ngram_context is None:"),
    ])
    edit(root / "ple_layer.py", [
        ("        kv, _ = self.kv_proj(embeddings)",
         "        from shared_tp2_serving_trace import tap_prefill_rows\n"
         "        tap_prefill_rows('engram-dequantized', embeddings)\n"
         "        kv, _ = self.kv_proj(embeddings)\n"
         "        tap_prefill_rows('engram-kv', kv)"),
        ("        # The short-conv op is a piecewise-graph splitting op:",
         "        tap_prefill_rows('engram-gated', gated_output)\n"
         "        tap_prefill_rows('engram-conv-input', conv_input)\n"
         "        # The short-conv op is a piecewise-graph splitting op:"),
        ("        return gated_output\n",
         "        tap_prefill_rows('engram-conv-output', gated_output)\n"
         "        return gated_output\n"),
    ])


def install_engram_breakable_candidate(root):
    edit(root / "ple_layer.py", [
        ("from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config",
         "from vllm.compilation.breakable_cudagraph import eager_break_during_capture\n"
         "from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config"),
        ("def qwen4_exp_ple_short_conv(",
         "@eager_break_during_capture\n"
         "def qwen4_exp_ple_short_conv("),
    ])


def install_captured_down_warmup(root):
    edit(root / "breakable_cudagraph.py", [
        ("        entry.input_addresses = self._collect_tensor_addresses(args, kwargs)\n",
         "        entry.input_addresses = self._collect_tensor_addresses(args, kwargs)\n"
         "        from shared_tp2_serving_trace import warm_captured_shared_down\n"
         "        warm_captured_shared_down(entry, kwargs)\n"),
    ])


def install_owned_forward_timing(root):
    edit(root / "model_runner.py", [
        ("        # Run model.\n        if batch_desc.cg_mode == CUDAGraphMode.FULL:",
         "        from shared_tp2_serving_trace import begin_owned_forward_timing\n"
         "        owned_forward_events = begin_owned_forward_timing()\n"
         "        # Run model.\n"
         "        if batch_desc.cg_mode == CUDAGraphMode.FULL:"),
        ("        from shared_tp2_serving_trace import record_execution\n"
         "        record_execution(input_batch, batch_desc.cg_mode)",
         "        if owned_forward_events is not None:\n"
         "            owned_forward_events[1].record()\n"
         "        from shared_tp2_serving_trace import record_execution\n"
         "        record_execution(input_batch, batch_desc.cg_mode, owned_forward_events)"),
    ])


if __name__ == "__main__":
    install_target = Path(sys.argv[1])
    if sys.argv[2:] == ["--candidate"]:
        install_candidate(install_target)
    elif sys.argv[2:] == ["--early-census"]:
        install_early_census(install_target)
    elif sys.argv[2:] == ["--decode-graph-journal"]:
        install_decode_graph_journal(install_target)
    elif sys.argv[2:] == ["--smoke-geometry"]:
        install_smoke_geometry(install_target)
    elif sys.argv[2:] == ["--prefill-output"]:
        install_prefill_output(install_target)
    elif sys.argv[2:] == ["--prefill-taps"]:
        install_prefill_taps(install_target)
    elif sys.argv[2:] == ["--prefill-hc-mix"]:
        install_prefill_hc_mix(install_target)
    elif sys.argv[2:] == ["--prefill-engram"]:
        install_prefill_engram(install_target)
    elif sys.argv[2:] == ["--engram-breakable-candidate"]:
        install_engram_breakable_candidate(install_target)
    elif sys.argv[2:] == ["--captured-down-warmup"]:
        install_captured_down_warmup(install_target)
    elif sys.argv[2:] == ["--owned-forward-timing"]:
        install_owned_forward_timing(install_target)
    elif not sys.argv[2:]:
        install(install_target)
    else:
        raise SystemExit("expected PATH [--candidate|--early-census]")
