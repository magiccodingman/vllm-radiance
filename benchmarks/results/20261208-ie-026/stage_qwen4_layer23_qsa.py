"""Add bounded QSA captures to the pinned QSA and row-parallel paths."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
for name in ("qsa_source", "qsa_output", "linear_source", "linear_output"):
    parser.add_argument(name, type=Path)
parser.add_argument("--layer", type=int, choices=(23, 31), default=23)
args = parser.parse_args()
qsa_source, qsa_output = args.qsa_source, args.qsa_output
linear_source, linear_output = args.linear_source, args.linear_output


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

linear_digests = {
    23: "82c8adf8b1faed5c5da2de8baea7287fad2aaa7bc2b519dafe798210a2d780b0",
    31: "9549494d351448f42a218fc46c91f8076bcab6f56ed073c173d1266fc6f67aa700be",
}
linear = read_pinned(linear_source, linear_digests[args.layer])
linear = insert_before(linear, '        if self.prefix.endswith((".linear_attn.out_proj", ".self_attn.o_proj")):\n', """
        trace_qsa23 = self.prefix.endswith(".layers.23.self_attn.o_proj")
        if trace_qsa23:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("qsa23.out_local", output_parallel)

""")
if args.layer == 23:
    linear = insert_before(linear, '        if trace_gdn_four:\n            observe_target_layer("gdn4.out_reduced", output)\n', """
        if trace_qsa23:
            observe_target_layer("qsa23.out_reduced", output)

""")

if args.layer == 31:
    qsa = qsa.replace('            observe_target_layer("qsa23.main-query", query)\n', "")
    qsa = qsa.replace(".layers.23.", ".layers.31.").replace("qsa23.", "qsa31.")
    linear = linear.replace("trace_qsa23", "trace_qsa31").replace(
        ".layers.23.self_attn.o_proj", ".layers.31.self_attn.o_proj"
    ).replace("qsa23.out_local", "qsa31.out_local")

for code, output in ((qsa, qsa_output), (linear, linear_output)):
    compile(code, str(output), "exec")
    with output.open("x") as stream:
        stream.write(code)
