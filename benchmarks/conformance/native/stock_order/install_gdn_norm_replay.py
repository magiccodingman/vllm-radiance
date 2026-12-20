"""Install bounded Layer 25 norm replay and projection observation."""
import argparse
from pathlib import Path


NORM = """        core_attn_out = self.norm(core_attn_out, z)
        self._radiance_gdn_component("gated-norm", core_attn_out)
"""
NORM_REPLAY = """        if ".layers.25." in self.prefix:
            from spec_state_boundary import replay_focal_norm
            normalized = replay_focal_norm(self.norm, core_attn_out, z, normalized)
"""
REDUCTION = """        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output_parallel)
"""
PROJECTION_TAP = """        if ".layers.25." in self.prefix and self.prefix.endswith(".linear_attn.out_proj"):
            from spec_state_boundary import capture_projection_before_reduce
            capture_projection_before_reduce(self, input_parallel, output_parallel)

"""


def install(gdn, linear, *, substitute=False, fixed_tile=False, fixed_candidate=False, family=False):
    if gdn.count(NORM) != 1 or linear.count(REDUCTION) != 1:
        raise ValueError("expected one stock norm and row-parallel reduction anchor")
    if sum((substitute, fixed_tile, fixed_candidate)) > 1:
        raise ValueError("select one norm diagnostic mode")
    tap = NORM_REPLAY
    if fixed_candidate:
        tap = tap.replace("z, normalized)", "z, normalized, substitute=True, fixed_candidate=True)")
    elif substitute:
        tap = tap.replace("z, normalized)", "z, normalized, substitute=True)")
    if family:
        if not fixed_candidate:
            raise ValueError("guarded normalization family requires fixed-candidate mode")
        tap += tap.replace(".layers.25.", ".layers.22.").replace("fixed_candidate=True)", "fixed_candidate=True, layer=22)")
    if fixed_tile:
        tap += """            from spec_state_boundary import observe_fixed_norm_tile
            observe_fixed_norm_tile(self.norm, core_attn_out, z)
"""
    updated_gdn = gdn.replace(NORM, """        normalized = self.norm(core_attn_out, z)
""" + tap + """        core_attn_out = normalized
        self._radiance_gdn_component("gated-norm", core_attn_out)
""")
    updated_linear = linear.replace(REDUCTION, PROJECTION_TAP + REDUCTION)
    compile(updated_gdn, "qwen_gdn_linear_attn.py", "exec")
    compile(updated_linear, "linear.py", "exec")
    return updated_gdn, updated_linear


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gdn", type=Path)
    parser.add_argument("linear", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--substitute", action="store_true")
    parser.add_argument("--fixed-tile", action="store_true")
    parser.add_argument("--fixed-candidate", action="store_true")
    parser.add_argument("--family", action="store_true")
    args = parser.parse_args()
    gdn, linear = install(args.gdn.read_text(), args.linear.read_text(), substitute=args.substitute, fixed_tile=args.fixed_tile, fixed_candidate=args.fixed_candidate, family=args.family)
    (args.destination / "qwen_gdn_linear_attn.py").write_text(gdn)
    (args.destination / "linear.py").write_text(linear)
