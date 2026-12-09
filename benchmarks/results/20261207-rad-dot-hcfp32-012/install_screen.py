"""Reuse the existing candidate custody, timing and stop harness."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
s = path.read_text()
def change(old, new):
    global s
    if s.count(old) != 1:
        raise ValueError(f"ambiguous screen anchor: {old}")
    s = s.replace(old, new, 1)


change('"""Bounded FP64 batched diagnostic; no outputs are returned to the model."""',
       '"""Bounded BF16/FP32 projection screen with independently frozen FP64 receipts."""')
start = s.index("    # FP64 input,")
end = s.index("    def check(", start)
s = s[:start] + '''    predicted = 2 * m * 256
    free, _ = torch.cuda.mem_get_info(actual.device)
    if free < predicted + 256 * 1024 * 1024:
        raise MemoryError("insufficient headroom for bounded projection screen")
    from fixed_projection import dispatch, project

    def candidate(x):
        return project(x, weight)[0]

''' + s[end:]
change("    projected = candidate(actual)", """    projected, compiled = project(actual, weight)
    observed_dispatch = dispatch(compiled)
    name = f"candidate-{site}-{label}-rank{rank}.json"
    fp64 = json.loads((ROOT / "frozen" / "fp64" / name).read_text())""")
change('    held_out = None', '''    if fp64["focal"]["stock_sha256"] != focal["stock_sha256"] or fp64["focal"]["changed"]:
        raise ValueError("frozen FP64/stock custody changed")
    focal["fp64_sha256"] = fp64["focal"]["candidate_sha256"]
    focal["fp64_exact"] = focal["candidate_sha256"] == focal["fp64_sha256"]
    held_out = None''')
change('    def measure(operation):', '''        for mode in ("batched_vs_stock", "candidate_solo_vs_stock"):
            old = fp64["held_out"][mode]
            new = held_out[mode]
            if fp64["held_out"]["input_sha256"] != held_out["input_sha256"] or old["stock_sha256"] != new["stock_sha256"] or old["changed"]:
                raise ValueError("held-out FP64/stock custody changed")
            new["fp64_sha256"] = old["candidate_sha256"]
            new["fp64_exact"] = new["candidate_sha256"] == new["fp64_sha256"]

    def measure(operation):''')
change('free_device_bytes=free, focal=focal, held_out=held_out, passed=passed,',
       'free_device_bytes=free, focal=focal, held_out=held_out, passed=passed,\n                  dispatch=observed_dispatch,')
compile(s, str(path), "exec")
path.write_text(s)
