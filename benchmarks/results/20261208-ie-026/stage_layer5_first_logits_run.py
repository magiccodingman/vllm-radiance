"""Clone a verified serving arm and attach its bounded private score probe."""

import argparse
import json
from pathlib import Path

from stage_layer5_first_logits import stage as stage_gpu_runner
from stage_layer5_staged_candidate import copy_sealed_inputs, digest


SITE = "/usr/local/lib/python3.14/dist-packages"
GPU_RUNNER = f"{SITE}/vllm/v1/worker/gpu/model_runner.py"
PROBE_DIR = "/radiance-first-logits"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"ambiguous first-logit launch anchor: {old!r}")
    return text.replace(old, new)


def stage(reference, target, receipt, runner):
    if (target.parent != reference.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer5-first-logits-")):
        raise ValueError("first-logit probe needs fresh sibling scratch")
    if ((reference / "exit-status.txt").read_text().strip() != "0"
            or not (reference / "restored-stream.json").stat().st_size):
        raise ValueError("probe-off serving arm failed or did not restore")
    report = json.loads(receipt.read_bytes())
    if (report["run"] != reference.name or report["mode"] not in ("noop", "candidate")
            or len(report["wires"]) != 6 or [row["rank"] for row in report["ranks"]] != [0, 1]
            or any(len(row["readbacks"]) != 5 for row in report["ranks"])):
        raise ValueError("first-logit probe needs a complete probe-off QKVZ assessment")

    inputs = copy_sealed_inputs(reference, target)
    hooks = target / "first-logit-hooks"
    hooks.mkdir()
    observer = Path(__file__).with_name("ie026_layer5_first_logits.py")
    (hooks / observer.name).write_bytes(observer.read_bytes())
    (hooks / "model_runner.py").write_text(stage_gpu_runner(runner.read_bytes()))
    raw = target / "first-logits"
    raw.mkdir(mode=0o700)
    inputs.extend((hooks / name).relative_to(target) for name in (observer.name, "model_runner.py"))

    compose = target / "target/compose.yml"
    launch = target / "run.sh"
    files = []
    for file in (compose, launch):
        source = file.read_text()
        if source.count(reference.name + "-target") != 1:
            raise ValueError(f"ambiguous probe-off service name in {file.name}")
        files.append(source.replace(reference.name, target.name))
    compose_text, launch_text = files
    compose.write_text(replace_once(replace_once(
        compose_text, "    volumes:\n",
        f"    volumes:\n      - {hooks / 'model_runner.py'}:{GPU_RUNNER}:ro\n"
        f"      - {hooks / observer.name}:{SITE}/{observer.name}:ro\n"
        f"      - {raw}:{PROBE_DIR}\n",
    ), "    environment:\n",
        f"    environment:\n      RADIANCE_DIAGNOSTIC_LAYER5_LOGITS: {PROBE_DIR}\n",
    ))
    solo = 'for repeat in 0 1 2; do\n  timeout -k 5 90 python3 "$r/gate/capture_grouped_mixed.py" "$r/solo/'
    grouped = 'for repeat in 0 1 2; do\n  if ((repeat == 0)); then'
    for arm, anchor in (("solo", solo), ("grouped", grouped)):
        head, rest = anchor.split("\n", 1)
        marker = f'  printf "%s\\n" "{arm}-$repeat" > "$r/first-logits/wave"\n'
        launch_text = replace_once(launch_text, anchor, head + "\n" + marker + rest)
    launch.write_text(launch_text)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "target", "receipt", "runner"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(args.reference.resolve(strict=True), args.target.resolve(strict=True), args.receipt, args.runner)
