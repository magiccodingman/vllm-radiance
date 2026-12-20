"""Create an isolated hook from the exact MV5BUXLd GDN module; this does not activate it."""

import argparse
from hashlib import sha256
from pathlib import Path

BASE = "3f8ff7cf767cc1667cd379b0fd246ba4427454c6ec24509bb84c1d29418d19c8"


def stage(source):
    if sha256(source.encode()).hexdigest() != BASE:
        raise ValueError("frozen GDN source changed")
    for name, indent in (("projected_states_qkvz", 12), ("mixed_qkvz", 8)):
        binding = (
            f'gdn_tap(self.prefix, "qkvz", {name}, weight=self.in_proj_qkvz.weight)'
        )
        if source.count(binding) != 1:
            raise ValueError("unexpected QKVZ hook count")
        lines = (
            "from ie026_qwen4_prefill_boundary import _gdn_scope, _layer2_gdn_operand_case",
            "from dense_qkvz_substitution import apply as dense_qkvz_apply",
            f"dense_qkvz_apply(self.prefix, hidden_states, {name}, self.in_proj_qkvz.weight, _gdn_scope, _layer2_gdn_operand_case - 1)",
        )
        source = source.replace(
            binding, binding + "".join("\n" + " " * indent + l for l in lines)
        )
    compile(source, "<dense-qkvz-live>", "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        stream.write(stage(args.base.read_text()))
