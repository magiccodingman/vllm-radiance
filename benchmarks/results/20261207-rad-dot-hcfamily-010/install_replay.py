"""Invoke the second replay through the existing scoped eager HC hook."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
old = '    event = getattr(context, "radiance_hc_event", None)\n    if event is None:\n        return'
new = '''    event = getattr(context, "radiance_hc_event", None)
    if event is None:
        hc4 = getattr(context, "radiance_hc4_event", None)
        if hc4 is not None:
            from replay_hc4 import replay_hc4
            replay_hc4(hc4, module, residual, attention, injection, xn, native_lowrank, combine_norm)
        return'''
if source.count(old) != 1:
    raise ValueError("ambiguous HC replay integration point")
source = source.replace(old, new)
compile(source, str(path), "exec")
path.write_text(source)
