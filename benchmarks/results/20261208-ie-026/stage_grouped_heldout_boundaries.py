"""Attach existing decoder boundary taps to the exact packaged model source."""

import argparse
from hashlib import sha256
from pathlib import Path

PLE_SHA = "81c716e0207715a306300babb6c66e49ca49202644fa20d9a43619a953bc0d56"
HC_SHA = "b953cdf0288cadef1ae96cce14f22c66bfa6a97e796c61d34f1479d70be02a70"
MODEL_SHA = "2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02"


def patch(payload, *, hc_inputs=False, hc_internal=False, moe=False, ple_bridge=False):
    if sha256(payload).hexdigest() != MODEL_SHA:
        raise ValueError("grouped held-out model source drift")
    source = payload.decode()
    start = source.index("        attn_hc = self.attn_hyper_connection\n")
    end = source.index("\n\nclass Qwen4ExpMixtureOfExperts", start)
    decoder = source[start:end]
    taps = (
        ("        attn_hc = self.attn_hyper_connection\n", 8, "entry", "hidden_states"),
        ("        if aux_taps is not None:\n", 8, "attention-input", "block_input"),
        ("        mlp_hc = self.mlp_hyper_connection\n", 8, "attention-output", "attn_out"),
        ("        if self.use_sequence_parallel:\n", 8, "mlp-input", "block_input"),
        ("        return hidden_states, mlp_out, injection\n", 8, "mlp-output", "mlp_out"),
    )
    if hc_inputs:
        call = (
            "        hidden_states, block_input, injection = mlp_hc.combine_and_mix(\n"
            "            hidden_states, attn_out, injection\n"
            "        )\n"
        )
        if hc_internal:
            wrapped = (
                "        with heldout_hc_scope(self.layer_idx, positions, self.use_hc_sequence_parallel):\n"
                + "".join("    " + line for line in call.splitlines(keepends=True))
            )
        else:
            wrapped = call
        bridge = (
            '        observe(self.layer_idx, "mlp-hc-residual-in", hidden_states, positions, self.use_hc_sequence_parallel)\n'
            '        observe(self.layer_idx, "mlp-hc-injection-in", injection, positions, self.use_hc_sequence_parallel)\n'
            + wrapped
            + '        observe(self.layer_idx, "mlp-hc-residual-out", hidden_states, positions, self.use_hc_sequence_parallel)\n'
        )
        if decoder.count(call) != 1:
            raise ValueError("missing or ambiguous MLP HyperConnection bridge")
        decoder = decoder.replace(call, bridge, 1)
    for anchor, indent, stage, value in taps:
        if decoder.count(anchor) != 1:
            raise ValueError(f"missing or ambiguous {stage} tap")
        call = (" " * indent + f'observe(self.layer_idx, "{stage}", {value}, '
                'positions, self.use_hc_sequence_parallel)\n')
        decoder = decoder.replace(anchor, call + anchor, 1)
    if ple_bridge:
        at_ple = "            hidden_states = self.ple(\n"
        after_ple = "        # Fuse a pending combine with this HC module's mix when possible.\n"
        if decoder.count(at_ple) != 1 or decoder.count(after_ple) != 1:
            raise ValueError("missing or ambiguous PLE boundary")
        decoder = decoder.replace(at_ple,
            '            if self.layer_idx == 1:\n'
            '                observe(self.layer_idx, "ple-input", hidden_states, positions, self.use_hc_sequence_parallel)\n'
            + at_ple, 1)
        decoder = decoder.replace(after_ple,
            '        if self.layer_idx == 1 and self.ple is not None:\n'
            '            observe(self.layer_idx, "ple-output", hidden_states, positions, self.use_hc_sequence_parallel)\n\n'
            + after_ple, 1)
    if moe:
        call = "            mlp_out = self.mlp(block_input)\n"
        if decoder.count(call) != 1:
            raise ValueError("missing or ambiguous MLP MoE call")
        decoder = decoder.replace(call,
            "            with moe_history_trace(self.mlp, positions, layer=self.layer_idx, heldout=True) as tap:\n"
            "                tap(\"input\", block_input)\n"
            "                mlp_out = self.mlp(block_input)\n"
            "                tap(\"output\", mlp_out)\n", 1)
        decoder = "        from ie026_qwen4_prefill_boundary import moe_history_trace\n" + decoder
    decoder = ("        from ie026_qwen4_prefill_boundary import observe_grouped_heldout as observe\n\n"
               + decoder)
    if hc_internal:
        decoder = "        from ie026_qwen4_prefill_boundary import heldout_hc_scope\n" + decoder
    result = source[:start] + decoder + source[end:]
    compile(result, "model.py", "exec")
    return result


def patch_hc(payload):
    if sha256(payload).hexdigest() != HC_SHA:
        raise ValueError("held-out HyperConnection source drift")
    source = payload.decode()
    start = source.index("        if (\n", source.index("    def combine_and_mix("))
    end = source.index("\n    def combine(", start)
    body = source[start:end]
    for anchor, stage, value in (
        ("        if self.use_combine:\n", "hc-combine-norm", "xn"),
        ("        lowrank = hc_silu(lowrank, self.hc_count)\n", "hc-down", "lowrank"),
        ("        if _RADIANCE_QWEN4_INVARIANT_KV:\n", "hc-silu", "lowrank"),
        ("        block_input = hc_gate_mix(xn, gate, self.hc_count)\n", "hc-up", "gate"),
        ("        return hidden_states, block_input, injection\n", "hc-gate-mix", "block_input"),
    ):
        if body.count(anchor) != 1:
            raise ValueError(f"missing or ambiguous {stage} tap")
        body = body.replace(anchor, f'        observe_heldout_hc("{stage}", {value})\n' + anchor, 1)
    projection = "            down_and_injection = self.input_mix_weight_down_block_inject(xn)\n"
    if body.count(projection) != 1:
        raise ValueError("missing or ambiguous packed HyperConnection projection")
    body = body.replace(projection, projection
                        + '            retain_grouped_hc_down("packed_output", down_and_injection,\n'
                          "                                   weight=self.input_mix_weight_down_block_inject.weight)\n"
                          "            apply_grouped_hc_down_reference(\n"
                          "                xn, down_and_injection, self.input_mix_weight_down_block_inject.weight)\n", 1)
    body = ("        from ie026_qwen4_prefill_boundary import (\n"
            "            apply_grouped_hc_down_reference, observe_heldout_hc, retain_grouped_hc_down,\n"
            "        )\n\n"
            + body)
    result = source[:start] + body + source[end:]
    compile(result, "hyperconnection.py", "exec")
    return result


def patch_ple(payload):
    if sha256(payload).hexdigest() != PLE_SHA:
        raise ValueError("held-out PLE source drift")
    source = payload.decode()
    start = source.index("        input_ids = input_ids.reshape(-1)\n", source.index("class Qwen4ExpPLELayer"))
    end = source.index("\n\ndef qwen4_exp_amd_ple_ngram_ids(", start)
    body = source[start:end]
    for anchor, stage, value in (
        ("        embeddings = self.ple_embedding(input_ids, query_start_loc, ngram_context)\n", "ple-token-ids", "input_ids"),
        ("        embeddings = self.ple_embedding.ngram_embedding.dequantize(\n", "ple-lookup", "embeddings"),
        ("        kv, _ = self.kv_proj(embeddings)\n", "ple-dequantized", "embeddings"),
        ("        key, value = kv.split(self.kv_proj.output_sizes, dim=-1)\n", "ple-kv-projection", "kv"),
        ("        # The short-conv op", "ple-gate", "gated_output"),
        ("        return gated_output\n", "ple-conv-residual-output", "gated_output"),
    ):
        if body.count(anchor) != 1:
            raise ValueError(f"missing or ambiguous {stage} tap")
        call = f'        observe(1, "{stage}", {value}, input_ids, self.use_sequence_parallel)\n'
        if stage == "ple-gate":
            call += '        observe(1, "ple-conv-input", conv_input, input_ids, self.use_sequence_parallel)\n'
        body = body.replace(anchor, call + anchor, 1)
    projection = "        kv, _ = self.kv_proj(embeddings)\n"
    if body.count(projection) != 1:
        raise ValueError("missing or ambiguous PLE KV projection")
    body = body.replace(projection, projection
                        + "        retain_heldout_ple_projection(embeddings, kv, self.kv_proj.weight)\n"
                          "        apply_heldout_ple_reference(embeddings, kv, self.kv_proj.weight)\n", 1)
    body = ("        from ie026_qwen4_prefill_boundary import observe_grouped_heldout as observe\n"
            "        from ie026_qwen4_prefill_boundary import (\n"
            "            apply_heldout_ple_reference, retain_heldout_ple_projection,\n"
            "        )\n\n" + body)
    result = source[:start] + body + source[end:]
    compile(result, "ple_layer.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hc-inputs", action="store_true")
    parser.add_argument("--hc-source", type=Path)
    parser.add_argument("--hc-output", type=Path)
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--ple-bridge", action="store_true")
    parser.add_argument("--ple-source", type=Path)
    parser.add_argument("--ple-output", type=Path)
    args = parser.parse_args()
    if bool(args.ple_source) != bool(args.ple_output) or (args.ple_source and not args.ple_bridge):
        parser.error("internal PLE probes require --ple-bridge and both PLE paths")
    if bool(args.hc_source) != bool(args.hc_output) or (args.hc_source and not args.hc_inputs):
        parser.error("internal probes require --hc-inputs and both HyperConnection paths")
    model = patch(args.source.read_bytes(), hc_inputs=args.hc_inputs, hc_internal=bool(args.hc_source), moe=args.moe, ple_bridge=args.ple_bridge)
    hc = patch_hc(args.hc_source.read_bytes()) if args.hc_source else None
    ple = patch_ple(args.ple_source.read_bytes()) if args.ple_source else None
    with args.output.open("x") as file:
        file.write(model)
    if hc is not None:
        with args.hc_output.open("x") as file:
            file.write(hc)
    if ple is not None:
        with args.ple_output.open("x") as file:
            file.write(ple)
