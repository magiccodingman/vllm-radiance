"""Observe local and reduced Qwen4 GDN projection outputs."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
layer = int(sys.argv[3]) if len(sys.argv) == 4 else 20
if layer not in (20, 21, 22, 24, 25, 26):
    raise SystemExit("expected layer 20, 21, 22, 24, 25 or 26")
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "82c8adf8b1faed5c5da2de8baea7287fad2aaa7bc2b519dafe798210a2d780b0":
    raise SystemExit("unexpected row-parallel diagnostic source")
code = raw.decode()
for anchor, capture in (
    ('        trace_gdn_four = self.prefix.endswith(".layers.4.linear_attn.out_proj")\n', """
        trace_gdn_twenty = self.prefix.endswith(".layers.20.linear_attn.out_proj")
        if trace_gdn_twenty:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("gdn20.out_local", output_parallel)
"""),
    ('            observe_target_layer("gdn4.out_reduced", output)\n', """
        if trace_gdn_twenty:
            observe_target_layer("gdn20.out_reduced", output)
"""),
):
    if code.count(anchor) != 1:
        raise SystemExit("unexpected layer-20 projection trace anchor")
    capture = capture.replace(".layers.20.", f".layers.{layer}.").replace("gdn20.", f"gdn{layer}.")
    code = code.replace(anchor, anchor + capture)
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
