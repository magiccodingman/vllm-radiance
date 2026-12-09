from pathlib import Path
import sys


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"ambiguous stock trace anchor: {old}")
    return source.replace(old, new, 1)


root = Path(sys.argv[1])
path = root / "hyperconnection.py"
head, tail = path.read_text().split("    def combine_and_mix(", 1)
tail = replace(tail,
               "                down_and_injection = self.input_mix_weight_down_block_inject(xn)",
               """                from stock_trace import trace_linear

                down_and_injection = trace_linear(self.input_mix_weight_down_block_inject, xn)""")
path.write_text(head + "    def combine_and_mix(" + tail)
path = root / "replay_gemm.py"
source = replace(path.read_text(),
                 '    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:',
                 '''    from stock_trace import save_indices
    save_indices(label, rank, normalized, weight, native, solo, reference)
    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:''')
path.write_text(source)
for name in ("hyperconnection.py", "replay_gemm.py", "stock_trace.py"):
    path = root / name
    compile(path.read_text(), str(path), "exec")
