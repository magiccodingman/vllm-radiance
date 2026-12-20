"""Stage the bounded IE-026 projection-family replay over layers five to eight."""
import argparse
import hashlib
from pathlib import Path

PATCHES = {
    "qwen_gdn_linear_attn.py": (
        "099d433a847d8d28be6a82aecdc43e26020624baf5de25b88c6670d02aa185d8",
        '            projected_states_ba, _ = self.in_proj_ba(hidden_states)\n',
        '''            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family

            projected_states_qkvz = replay_projection_family(
                self.prefix, "qkvz", hidden_states, projected_states_qkvz
            )
''',
    ),
    "linear.py": (
        "149e75debdcefd3d6b2bd867ebd81d80e211e90af4ee56205f72aa20dae32353",
        '        if self.reduce_results and self.tp_size > 1:\n',
        '''        if self.prefix.endswith((".linear_attn.out_proj", ".self_attn.o_proj")):
            from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family

            output_parallel = replay_projection_family(self.prefix, "out", input_parallel, output_parallel)

''',
    ),
    "qsa.py": (
        "7f55806fb7128e82e9a7d32fb3d2992527a0a5bc0ba1c4a25559a0d676f8b3b1",
        '        observe_qsa("effective-qkv", qkv)\n',
        '''        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family

        qkv = replay_projection_family(self.layer_name, "qkv", hidden_states, qkv)
''',
    ),
    "hyperconnection.py": (
        "9e8f99c87da65de6ebe9c501f457b385dd4e476fadd5b0cd866201cf093cb77a",
        '        lowrank = hc_silu(lowrank, self.hc_count)\n',
        '''        from vllm.v1.worker.gpu.radiance_grouped_observer import replay_projection_family

        hc_prefix = self.input_mix_weight_up.prefix
        lowrank = replay_projection_family(hc_prefix, "down", xn, lowrank)
''',
    ),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
for filename, (digest, anchor, prefix) in PATCHES.items():
    raw = (args.source / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise SystemExit(f"Unexpected staged source for {filename}")
    code = raw.decode()
    if filename == "hyperconnection.py":
        index = code.index("    def combine_and_mix(")
        head, body = code[:index], code[index:]
        up = "        block_input = hc_gate_mix(xn, gate, self.hc_count)\n"
        if body.count(up) != 1:
            raise SystemExit("Ambiguous HyperConnection up projection anchor")
        body = body.replace(up, '        gate = replay_projection_family(hc_prefix, "up", lowrank, gate)\n' + up)
    else:
        head, body = "", code
    if body.count(anchor) != 1:
        raise SystemExit(f"Ambiguous projection anchor for {filename}")
    code = head + body.replace(anchor, prefix + anchor)
    destination = args.output / filename
    compile(code, str(destination), "exec")
    with destination.open("x") as stream:
        stream.write(code)
