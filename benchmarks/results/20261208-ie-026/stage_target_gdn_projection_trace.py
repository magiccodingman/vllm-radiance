"""Observe the selected GDN projection on both sides of its native TP reduction."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
flags = sys.argv[3:]
if len(flags) != len(set(flags)) or set(flags) - {"--substitution", "--qsa-output", "--gdn-four", "--gdn-four-replay"}:
    raise SystemExit("unexpected row-parallel projection trace mode")
substitution = "--substitution" in flags
qsa_output = "--qsa-output" in flags
if "--gdn-four-replay" in flags and "--gdn-four" not in flags:
    raise SystemExit("--gdn-four-replay requires --gdn-four")
if qsa_output and not substitution:
    raise SystemExit("--qsa-output requires the carried GDN substitution")
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0":
    raise SystemExit("unexpected row-parallel linear source")
code = raw.decode()
old = """        output_parallel = apply_flattened(apply, input_parallel)

        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output_parallel)
        else:
            output = output_parallel
"""
new = """        output_parallel = apply_flattened(apply, input_parallel)

        trace_gdn = self.prefix.endswith(".layers.2.linear_attn.out_proj")
        if trace_gdn:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("gdn.out_local", output_parallel)

        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output_parallel)
        else:
            output = output_parallel

        if trace_gdn:
            observe_target_layer("gdn.out_reduced", output)
"""
if substitution:
    anchor = '            observe_target_layer("gdn.out_local", output_parallel)\n'
    new = new.replace(anchor, anchor + """
            from vllm.v1.worker.gpu.radiance_grouped_observer import substitute_gdn_projection

            output_parallel = substitute_gdn_projection(input_parallel, output_parallel)
            observe_target_layer("gdn.out_replayed", output_parallel)
""")
if qsa_output:
    new = new.replace(
        '        trace_gdn = self.prefix.endswith(".layers.2.linear_attn.out_proj")\n',
        '        trace_qsa = self.prefix.endswith(".layers.3.self_attn.o_proj")\n'
        '        trace_gdn = self.prefix.endswith(".layers.2.linear_attn.out_proj")\n',
    )
    anchor = "        if self.reduce_results and self.tp_size > 1:\n"
    new = new.replace(anchor, """        if trace_qsa:
            from vllm.v1.worker.gpu.radiance_grouped_observer import (
                observe_target_layer, substitute_target_projection,
            )

            observe_target_layer("qsa.out_local", output_parallel)
            output_parallel = substitute_target_projection(
                input_parallel, output_parallel, site="qsa.out", rank=self.tp_rank,
                marker="target-qsa-out-substitution",
            )
            observe_target_layer("qsa.out_replayed", output_parallel)

""" + anchor)
    new += """
        if trace_qsa:
            observe_target_layer("qsa.out_reduced", output)
"""
if "--gdn-four" in flags:
    anchor = "        if self.reduce_results and self.tp_size > 1:\n"
    new = new.replace(anchor, """        trace_gdn_four = self.prefix.endswith(".layers.4.linear_attn.out_proj")
        if trace_gdn_four:
            from vllm.v1.worker.gpu.radiance_grouped_observer import observe_target_layer

            observe_target_layer("gdn4.out_local", output_parallel)

""" + anchor)
    new += """
        if trace_gdn_four:
            observe_target_layer("gdn4.out_reduced", output)
"""
if "--gdn-four-replay" in flags:
    anchor = '            observe_target_layer("gdn4.out_local", output_parallel)\n'
    new = new.replace(anchor, anchor + """            from vllm.v1.worker.gpu.radiance_grouped_observer import substitute_target_projection

            output_parallel = substitute_target_projection(
                input_parallel, output_parallel, site="gdn4.out", rank=self.tp_rank,
                marker="target-gdn-four-replay",
            )
            observe_target_layer("gdn4.out_replayed", output_parallel)
""")
if code.count(old) != 1:
    raise SystemExit("row-parallel projection trace anchor mismatch")
code = code.replace(old, new)
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
