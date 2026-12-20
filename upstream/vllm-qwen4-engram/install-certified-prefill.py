"""Install the opt-in certified prefill hooks on the checked Qwen4 image."""

import argparse
from hashlib import sha256
from pathlib import Path

RUNNER = "vllm/v1/worker/gpu/model_runner.py"
QSA = "vllm/models/qwen4_exp/amd/qsa.py"
GDN = "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"

EXPECTED = {
    RUNNER: "cc4b92330b7aea2ba280ce2d3b7c5aa36c8abaf82dbbe396d44a1124f12efc4c",
    QSA: "bb1a97c45cb1b5333e84a1952a9cd7607fc2792eb307316d02251dd798702c4a",
    GDN: "7c174c46867216771c1d05eee0c49358f295bb662850e518a42ec5e4030032b1",
}


def insert_once(source, anchor, inserted):
    if source.count(anchor) != 1:
        raise ValueError("certified prefill hook anchor changed")
    return source.replace(anchor, inserted, 1)


def patch_runner(source):
    anchor = "        with projection_scope(input_batch, batch_desc.cg_mode.name):\n"
    return insert_once(source, anchor, """        from vllm.radiance_certified_prefill import scope as certified_prefill_scope

        with (projection_scope(input_batch, batch_desc.cg_mode.name),
              certified_prefill_scope(input_batch, batch_desc.cg_mode.name)):
""")


def patch_qsa(source):
    anchor = "        qkv, _ = self.qkv_proj(hidden_states)\n"
    return insert_once(source, anchor, anchor + """        if ".layers.3." in self.layer_name:
            from vllm.radiance_certified_prefill import apply as certified_prefill

            certified_prefill("main_qkv", hidden_states, qkv, self.qkv_proj.weight)
""")


def patch_gdn(source):
    anchor = """            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            projected_states_ba, _ = self.in_proj_ba(hidden_states)
"""
    replacement = """            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            if ".layers.4." in "." + self.prefix:
                from vllm.radiance_certified_prefill import apply as certified_prefill

                certified_prefill(
                    "gdn_qkvz", hidden_states, projected_states_qkvz, self.in_proj_qkvz.weight,
                )
            projected_states_ba, _ = self.in_proj_ba(hidden_states)
"""
    return insert_once(source, anchor, replacement)


def install(root):
    pending = {}
    for name, transform in ((RUNNER, patch_runner), (QSA, patch_qsa), (GDN, patch_gdn)):
        path = root / name
        original = path.read_bytes()
        if sha256(original).hexdigest() != EXPECTED[name]:
            raise ValueError(f"unsupported certified prefill source: {name}")
        updated = transform(original.decode())
        compile(updated, str(path), "exec")
        pending[path] = updated
    for path, text in pending.items():
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("purelib", type=Path)
    install(parser.parse_args().purelib)
