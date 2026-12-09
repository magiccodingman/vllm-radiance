from pathlib import Path
import sys


def replace(path, anchor, body):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"ambiguous candidate hook in {path}")
    source = source.replace(anchor, body, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


root = Path(sys.argv[1])
anchor = '    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:'
replace(root / "replay_gemm.py", anchor, '''    from candidate import evaluate
    evaluate("layer3-mlp", label, rank, matrix, linear, low, solo)
''' + anchor)
anchor = '    with (ROOT / f"hc4-replay-{label}-rank{rank}.json").open("x") as stream:'
replace(root / "replay_hc4.py", anchor, '''    from candidate import evaluate
    evaluate("layer4-attention", label, rank, mixed, linear, low, skinny[:low])
''' + anchor)
