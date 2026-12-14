"""Add deferred layer-two captures to the pinned stock Triton GDN diagnostic."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
flags = sys.argv[3:]
allowed = {"--layer-four", "--layer-four-replay", "--layer-thirteen", "--norm-replay", "--layer-eighteen", "--layer-twenty", "--layer-twenty-one", "--layer-twenty-two", "--layer-twenty-four", "--layer-twenty-five", "--layer-twenty-six"}
if len(flags) != len(set(flags)) or set(flags) - allowed:
    raise SystemExit("unexpected GDN trace mode")
layer_four = "--layer-four" in flags
layer_four_replay = "--layer-four-replay" in flags
layer_thirteen = "--layer-thirteen" in flags
norm_replay = "--norm-replay" in flags
layer_eighteen = "--layer-eighteen" in flags
layer_twenty = "--layer-twenty" in flags
layer_twenty_one = "--layer-twenty-one" in flags
layer_twenty_two = "--layer-twenty-two" in flags
layer_twenty_four = "--layer-twenty-four" in flags
layer_twenty_five = "--layer-twenty-five" in flags
layer_twenty_six = "--layer-twenty-six" in flags
if any((layer_eighteen, layer_twenty, layer_twenty_one, layer_twenty_two, layer_twenty_four, layer_twenty_five, layer_twenty_six)) and not layer_thirteen:
    raise SystemExit("later GDN captures require --layer-thirteen")
if norm_replay and not layer_thirteen:
    raise SystemExit("--norm-replay requires --layer-thirteen")
if layer_thirteen and not layer_four:
    raise SystemExit("--layer-thirteen requires --layer-four")
if layer_four_replay and not layer_four:
    raise SystemExit("--layer-four-replay requires --layer-four")
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "4f176b721732104b62caed1610184ad433d7974172414fd723ad28c25a8223df":
    raise SystemExit("unexpected Qwen GDN diagnostic source")
code = raw.decode()
anchors = {
    "        core_attn_out = self.norm(core_attn_out, z)\n": """        if self.prefix.endswith(".layers.2.linear_attn"):
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("gdn.recurrent", core_attn_out)
            observe_target_layer("gdn.z", z)
        core_attn_out = self.norm(core_attn_out, z)
        if self.prefix.endswith(".layers.2.linear_attn"):
            observe_target_layer("gdn.normalized", core_attn_out)
""",
    "        a = a[:num_actual_tokens]\n\n        # 1. Convolution sequence transformation\n": """        a = a[:num_actual_tokens]

        trace_pure_spec = (
            self.prefix.endswith(".layers.2.linear_attn")
            and num_actual_tokens == mixed_qkv.shape[0]
            and spec_sequence_masks is not None
            and attn_metadata.num_prefills == attn_metadata.num_decodes == 0
        )
        if trace_pure_spec:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("gdn.qkv", mixed_qkv)
            observe_target_layer("gdn.a", a)
            observe_target_layer("gdn.b", b)

        # 1. Convolution sequence transformation
""",
    "        # 1.2: Process the remaining part\n": """        if trace_pure_spec:
            observe_target_layer("gdn.conv", mixed_qkv_spec)

        # 1.2: Process the remaining part
""",
}
for old, new in anchors.items():
    if code.count(old) != 1:
        raise SystemExit(f"GDN trace anchor mismatch: {old!r}")
    if layer_four:
        traced_layers = (2, 4, 13) if layer_thirteen else (2, 4)
        later_layers = tuple(layer for layer, enabled in (
            (18, layer_eighteen), (20, layer_twenty), (21, layer_twenty_one),
            (22, layer_twenty_two), (24, layer_twenty_four), (25, layer_twenty_five), (26, layer_twenty_six),
        ) if enabled)
        traced_layers += later_layers
        suffixes = tuple(f".layers.{layer}.linear_attn" for layer in traced_layers)
        site_prefix = '            site_prefix = "gdn4." if self.prefix.endswith(".layers.4.linear_attn") else "gdn."\n'
        if layer_thirteen:
            site_prefix += '            if self.prefix.endswith(".layers.13.linear_attn"):\n                site_prefix = "gdn13."\n'
        for layer in later_layers:
            site_prefix += (
                f'            if self.prefix.endswith(".layers.{layer}.linear_attn"):\n'
                f'                site_prefix = "gdn{layer}."\n'
            )
        new = new.replace(
            'self.prefix.endswith(".layers.2.linear_attn")',
            f'self.prefix.endswith({suffixes!r})',
        )
        new = new.replace(
            'from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n',
            'from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer\n'
            + site_prefix,
        )
        new = new.replace('observe_target_layer("gdn.', 'observe_target_layer(site_prefix + "')
    code = code.replace(old, new)
if layer_four_replay:
    anchor = "            projected_states_ba, _ = self.in_proj_ba(hidden_states)\n"
    if code.count(anchor) != 1:
        raise SystemExit("unexpected ROCm packed QKVZ projection anchor")
    code = code.replace(anchor, """            if self.prefix.endswith(".layers.4.linear_attn"):
                from vllm.v1.worker.gpu.radiance_grouped_observer import (
                    observe_target_layer, substitute_target_projection,
                )

                observe_target_layer("gdn4.qkvz_raw", projected_states_qkvz)
                projected_states_qkvz = substitute_target_projection(
                    hidden_states, projected_states_qkvz, site="gdn4.qkvz", rank=self.tp_rank,
                    marker="target-gdn-four-replay",
                )
                observe_target_layer("gdn4.qkvz_replayed", projected_states_qkvz)
""" + anchor)
if layer_thirteen:
    anchor = "            projected_states_ba, _ = self.in_proj_ba(hidden_states)\n"
    if code.count(anchor) != 1:
        raise SystemExit("unexpected carried projection-family anchor")
    code = code.replace(anchor, """            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family

            projected_states_qkvz = replay_projection_family(
                self.prefix, "qkvz", hidden_states, projected_states_qkvz
            )
""" + anchor)
if norm_replay:
    original = "        core_attn_out = self.norm(core_attn_out, z)\n"
    if code.count(original) != 1:
        raise SystemExit("unexpected GDN normalization anchor")
    code = code.replace(original, '''        trace_norm = self.prefix.endswith(".layers.13.linear_attn")
        if trace_norm:
            norm_input = core_attn_out
        core_attn_out = self.norm(core_attn_out, z)
        if trace_norm:
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_gdn_norm

            observe_target_layer("gdn13.normalized", core_attn_out)
            core_attn_out = replay_gdn_norm(self.norm, norm_input, z, core_attn_out)
            observe_target_layer("gdn13.normalized_replayed", core_attn_out)
''')
    code = code.replace('            observe_target_layer(site_prefix + "normalized", core_attn_out)',
                        '            if not trace_norm:\n                observe_target_layer(site_prefix + "normalized", core_attn_out)')
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
