from pathlib import Path
import sys
import time

sys.path[:0] = ["source"]
import serve_screen as s  # noqa: E402

s.address = "http://127.0.0.1:" + sys.argv[1]
d = Path(sys.argv[2])
for i in range(150):
    try:
        with s.request("/health"):
            break
    except OSError:
        time.sleep(0.5)
else:
    raise RuntimeError("no server")
from service import panel  # noqa: E402
from behavior import run_rendered  # noqa: E402

for sub in ("service", "apps"):
    (d / sub).mkdir()
panel(d / "service")
run_rendered(d / "apps")
