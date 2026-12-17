"""Stage the historical matched serving profile with bounded target tracing."""

import hashlib
from pathlib import Path
import shutil
import sys


old, new, observer = map(Path, sys.argv[1:])
for name in ("iteration_timing.py", "model_runner.py", "cudagraph_utils.py", "stream.py"):
    shutil.copy2(old / name, new / name)
shutil.copytree(old / "gate", new / "gate", ignore=shutil.ignore_patterns("__pycache__"))
if observer.parent != new:
    shutil.copy2(observer, new / observer.name)

model = new / "model_runner.py"
source = model.read_text()
anchor = "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)"
if source.count(anchor) != 1:
    raise ValueError("target graph anchor changed")
source = source.replace(anchor, """            from a12_roctx_serving_regions import trace_target_graph

            with trace_target_graph(batch_desc):
    """ + anchor)
compile(source, str(model), "exec")
model.write_text(source)

launcher = new / "launch-traced.sh"
launcher.write_text("""#!/bin/bash
set -euo pipefail
exec rocprofv3 --selected-regions --marker-trace --hip-graph-trace --kernel-trace \
    -f json -d /a12-control/traces -- vllm serve "$@"
""")
runner = (old / "run.sh").read_text().replace(old.name, new.name)
anchor = 'for repeat in 0 1 2; do'
if runner.count(anchor) != 1:
    raise ValueError("historical request loop changed")
runner = runner.replace(anchor, '''for repeat in 0 1 2 3; do
    if [[ "$repeat" == 2 ]]; then touch "$dir/control/trace-next"; fi
    if [[ "$repeat" == 3 ]]; then rm "$dir/control/trace-next"; fi''')
anchor = '--salt "tp2-fp8-QWbPNJWt-$mark"'
if runner.count(anchor) != 1:
    raise ValueError("historical prompt salt changed")
runner = runner.replace(anchor, '--salt "tp2-fp8-QWbPNJWt-2048-c1-r$((repeat == 0 ? 0 : 1))"')
(new / "run.sh").write_text(runner)
for lane in ("a1", "a2"):
    src, dst = old / lane, new / lane
    dst.mkdir()
    control = dst / "control"
    control.mkdir()
    (control / "traces").mkdir()
    shutil.copy2(src / "candidate.env", dst / "candidate.env")
    compose = (src / "compose.yml").read_text().replace(old.name, new.name)
    anchor = "    pull_policy: never\n"
    if compose.count(anchor) != 1:
        raise ValueError("historical entrypoint anchor changed")
    compose = compose.replace(anchor, anchor + '    entrypoint: ["/bin/bash", "/a12-launch.sh"]\n')
    anchor = "      - qwen4-cache:/cache\n"
    if compose.count(anchor) != 1:
        raise ValueError("historical cache mount changed")
    compose = compose.replace(anchor, anchor + f"""      - {launcher}:/a12-launch.sh:ro
      - {new / observer.name}:/usr/local/lib/python3.14/dist-packages/{observer.name}:ro
      - {control}:/a12-control
""")
    (dst / "compose.yml").write_text(compose)
    files = [dst / "compose.yml", dst / "candidate.env", model, launcher, new / observer.name,
             new / "iteration_timing.py", new / "cudagraph_utils.py", new / "run.sh"]
    (dst / "inputs.sha256").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in files
    ))
