"""Add bounded layer-23 captures to the pinned QSA and row-parallel paths."""
import hashlib
import sys
from pathlib import Path

qsa_source, qsa_output, linear_source, linear_output = map(Path, sys.argv[1:])


def read_pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise SystemExit(f"unexpected source identity: {path.name}")
    return raw.decode()


def insert_before(code, anchor, text):
    if code.count(anchor) != 1:
        raise SystemExit(f"unexpected trace anchor {anchor!r}")
    return code.replace(anchor, text + anchor)


qsa = read_pinned(qsa_source, "29b07e4d43f78680c0cc466d33576805f7b20d4b6005b9321596b8bb76d95a34")
qsa = insert_before(qsa, "        impl.forward(\n            self,\n            query,\n", """
        if ".layers.23." in self.layer_name:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("qsa23.selected", selected)
            observe_target_layer("qsa23.main-query", query)
""")
qsa = insert_before(qsa, '        observe_qsa("input", hidden_states)\n', """
            if ".layers.23." in self.layer_name and stage in (
                "raw-qkv", "attention-result", "projection-input",
            ):
                from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

                observe_target_layer("qsa23." + stage, value)
""")

linear = read_pinned(linear_source, "82c8adf8b1faed5c5da2de8baea7287fad2aaa7bc2b519dafe798210a2d780b0")
linear = insert_before(linear, '        if self.prefix.endswith((".linear_attn.out_proj", ".self_attn.o_proj")):\n', """
        trace_qsa23 = self.prefix.endswith(".layers.23.self_attn.o_proj")
        if trace_qsa23:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("qsa23.out_local", output_parallel)

""")
linear = insert_before(linear, '        if trace_gdn_four:\n            observe_target_layer("gdn4.out_reduced", output)\n', """
        if trace_qsa23:
            observe_target_layer("qsa23.out_reduced", output)

""")

for code, output in ((qsa, qsa_output), (linear, linear_output)):
    compile(code, str(output), "exec")
    with output.open("x") as stream:
        stream.write(code)
