"""Render isolated historical-image transport crossover inputs."""

import hashlib
from pathlib import Path
import shutil
import sys


baseline, output, cache_run = map(Path, sys.argv[1:])
order = ("a1", "b1", "b2", "a2")
if (cache_run / "exit-status.txt").read_text().strip() != "0":
    raise ValueError("the retained compiler profiles must have closed")
for name in ("iteration_timing.py", "model_runner.py", "cudagraph_utils.py", "stream.py"):
    shutil.copy2(baseline / name, output / name)
shutil.copytree(baseline / "gate", output / "gate", ignore=shutil.ignore_patterns("__pycache__"))

runner = (baseline / "run.sh").read_text().replace(baseline.name, output.name)
targets = " ".join(f"qwen4-engram-io_uring-{output.name}-{lane}" for lane in order)
original_targets = " ".join(f"qwen4-engram-io_uring-{output.name}-{lane}" for lane in ("a1", "a2"))
if runner.count(f"targets=({original_targets})") != 1 or runner.count("for lane in a1 a2; do") != 2:
    raise ValueError("unexpected historical lane controller")
runner = runner.replace(f"targets=({original_targets})", f"targets=({targets})")
runner = runner.replace("for lane in a1 a2; do", f"for lane in {' '.join(order)}; do")
(output / "run.sh").write_text(runner)

for lane in order:
    source_lane = "a1" if lane.startswith("a") else "a2"
    source = baseline / "a1"
    destination = output / lane
    destination.mkdir()
    env = (source / "candidate.env").read_text()
    retained_env = (cache_run / source_lane / "candidate.env").read_text()
    if env != retained_env or env.count("QWEN4_NCCL_P2P_DISABLE=1\n") != 1:
        raise ValueError("retained cache does not have the expected base identity")
    if lane.startswith("b"):
        env = env.replace("QWEN4_NCCL_P2P_DISABLE=1\n", "QWEN4_NCCL_P2P_DISABLE=0\n")
    (destination / "candidate.env").write_text(env)
    compose = (source / "compose.yml").read_text().replace(baseline.name, output.name)
    compose = compose.replace(f"container_name: qwen4-engram-io_uring-{output.name}-a1",
                              f"container_name: qwen4-engram-io_uring-{output.name}-{lane}")
    anchor = '      NCCL_GRAPH_MIXING_SUPPORT: "1"\n'
    if compose.count(anchor) != 1:
        raise ValueError("historical RCCL environment anchor drifted")
    compose = compose.replace(anchor, anchor + '      NCCL_DEBUG: INFO\n      NCCL_DEBUG_SUBSYS: INIT,GRAPH\n')
    volume = f"ie026-a11-{cache_run.name.rsplit('-', 1)[-1].lower()}-{source_lane}_qwen4-cache"
    anchor = "volumes:\n  qwen4-cache:\nnetworks:"
    if compose.count(anchor) != 1:
        raise ValueError("historical compiler cache mount drifted")
    compose = compose.replace(anchor, f"volumes:\n  qwen4-cache:\n    external: true\n"
                              f"    name: {volume}\nnetworks:")
    (destination / "compose.yml").write_text(compose)
    files = [destination / "compose.yml", destination / "candidate.env", output / "run.sh",
             output / "iteration_timing.py", output / "model_runner.py", output / "cudagraph_utils.py"]
    (destination / "inputs.sha256").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in files
    ))
