"""Retain the sealed fixture driver and change only peer admission."""
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
for old, new in (
    ('    barrier = Barrier(2)', '    solo = label.startswith("solo-")\n    barrier = Barrier(1 if solo else 2)'),
    ('    if container:\n', '    if container and not solo:\n'),
    ('            rows = list(pool.map(run, (0, 1)))',
     '            rows = list(pool.map(run, (1,) if solo else (0, 1)))'),
):
    if s.count(old) != 1:
        raise ValueError("expected unique retained driver anchor")
    s = s.replace(old, new, 1)
compile(s, str(p), "exec")
p.write_text(s)
