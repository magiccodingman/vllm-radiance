"""Observe the selected GDN projection on both sides of its native TP reduction."""
import hashlib
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:3])
substitution = sys.argv[3:] == ["--substitution"]
if sys.argv[3:] and not substitution:
    raise SystemExit("expected --substitution")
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
if code.count(old) != 1:
    raise SystemExit("row-parallel projection trace anchor mismatch")
code = code.replace(old, new)
compile(code, str(output), "exec")
with output.open("x") as stream:
    stream.write(code)
