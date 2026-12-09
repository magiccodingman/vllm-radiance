"""Wire the offline screen into the existing authenticated replay hook."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
for filename, marker, insertion in (
    ("replay_gemm.py", '    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:',
     '    screen("layer3-mlp", label, rank, matrix, linear, solo)\n'),
    ("replay_hc4.py", '    with (ROOT / f"hc4-replay-{label}-rank{rank}.json").open("x") as stream:',
     '    screen("layer4-attention", label, rank, mixed, linear, skinny[:low])\n'),
):
    path = root / filename
    source = path.read_text()
    if source.count(marker) != 1:
        raise ValueError(f"ambiguous screen anchor in {filename}")
    source = source.replace(marker, "    from screen import screen\n" + insertion + marker, 1)
    compile(source, str(path), "exec")
    path.write_text(source)
