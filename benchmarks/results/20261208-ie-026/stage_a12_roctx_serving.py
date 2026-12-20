"""Stage the historical matched serving profile with bounded target tracing."""

import hashlib
from pathlib import Path
import shutil
import sys


old, new, observer = map(Path, sys.argv[1:4])
cache_run = Path(sys.argv[4]) if len(sys.argv) >= 5 else None
asynchronous = sys.argv[5:] == ["--async"]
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
    --disable-signal-handlers true --process-sync false \
    -f json -d /a12-control/traces -- vllm serve "$@"
""")
runner = (old / "run.sh").read_text().replace(old.name, new.name)
anchor = 'for repeat in 0 1 2; do'
if runner.count(anchor) != 1:
    raise ValueError("historical request loop changed")
runner = runner.replace(anchor, '''for repeat in 0 1 2 3; do
    case "$repeat" in
      2) printf '%s\\n' async >"$dir/control/trace-next" ;;
      3) rm "$dir/control/trace-next" ;;
    esac''' if asynchronous else '''for repeat in 0 1 2 3 4 5; do
    case "$repeat" in
      2) printf '%s\\n' sync >"$dir/control/trace-next" ;;
      4) printf '%s\\n' trace >"$dir/control/trace-next" ;;
      3|5) rm "$dir/control/trace-next" ;;
    esac''')
anchor = '--salt "tp2-fp8-QWbPNJWt-$mark"'
if runner.count(anchor) != 1:
    raise ValueError("historical prompt salt changed")
runner = runner.replace(anchor, '--salt "tp2-fp8-QWbPNJWt-2048-c1-r$((repeat == 0 ? 0 : 1))"')
anchor = '  sudo -n docker stop --timeout 10 "$target" >/dev/null'
if runner.count(anchor) != 1:
    raise ValueError("historical session shutdown anchor changed")
runner = runner.replace(anchor, """  sudo -n docker stop --timeout 40 "$target" >/dev/null
  sudo -n docker logs --timestamps "$target" >"$dir/server-final.log" 2>&1
  sudo -n docker inspect -f '{{.State.ExitCode}} {{.State.OOMKilled}}' "$target" >"$dir/container-exit.txt"
""")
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
    if cache_run:
        prior = (cache_run / lane / "compose.yml").read_text()
        if ((cache_run / "exit-status.txt").read_text().strip() != "0"
                or (cache_run / lane / "candidate.env").read_bytes() != (src / "candidate.env").read_bytes()
                or cache_run.name not in prior):
            raise ValueError("retained compiler volume does not match the archived lane")
        volume = f"ie026-a11-{cache_run.name.rsplit('-', 1)[-1].lower()}-{lane}_qwen4-cache"
        anchor = "volumes:\n  qwen4-cache:\nnetworks:"
        if compose.count(anchor) != 1:
            raise ValueError("historical cache declaration changed")
        compose = compose.replace(anchor, f"volumes:\n  qwen4-cache:\n    external: true\n"
                                 f"    name: {volume}\nnetworks:")
    (dst / "compose.yml").write_text(compose)
    files = [dst / "compose.yml", dst / "candidate.env", model, launcher, new / observer.name,
             new / "iteration_timing.py", new / "cudagraph_utils.py", new / "run.sh"]
    (dst / "inputs.sha256").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in files
    ))
