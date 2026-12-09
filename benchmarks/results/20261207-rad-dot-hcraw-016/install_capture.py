from pathlib import Path
import sys


def change(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"ambiguous capture source anchor: {path}")
    source = source.replace(old, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


root = Path(sys.argv[1])
anchor = '    with (ROOT / f"hc4-replay-{label}-rank{rank}.json").open("x") as stream:'
change(root / "replay_hc4.py", anchor, '''    from capture_rows import capture
    capture(label, rank, x, linear, low, skinny[:low], weight)
''' + anchor)
change(root / "passive_hc.py", '''        if boundary in ("residual", "attention", "injection"):
            path = MARKER.parent / f"{label}-rank{rank}-{boundary}.bin"
            with path.open("xb") as stream:
                stream.write(exact)
''', "")
