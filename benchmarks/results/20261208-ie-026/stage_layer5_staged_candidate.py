"""Clone only sealed no-op inputs into a new layer-five candidate run."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def copy_sealed_inputs(source, target):
    relative_inputs = []
    for line in (source / "target/inputs.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = Path(name)
        relative = path.relative_to(source)
        if path.resolve() != path or relative in relative_inputs or digest(path) != expected:
            raise ValueError(f"serving source drift at {relative}")
        relative_inputs.append(relative)
    for relative in relative_inputs:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, destination)
    return relative_inputs


def stage(noop, target, *, site="attention"):
    locations = {"attention": ("staged", "RADIANCE_DIAGNOSTIC_LAYER5_STAGED"),
                 "mlp": ("mlp", "RADIANCE_DIAGNOSTIC_LAYER5_MLP_STAGED")}
    lane, mode = locations[site]
    if (target.parent != noop.parent or target == noop
            or not target.name.startswith(f"ie026-a12-layer5-{lane}-candidate-")
            or any(target.iterdir())):
        raise ValueError("candidate needs a new empty sibling scratch directory")
    if (noop / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("no-op runner did not exit cleanly")
    if site == "mlp" and not (noop / "restored-stream.json").stat().st_size:
        raise ValueError("MLP no-op has no restoration smoke receipt")
    assessment = json.loads((noop / "analysis/noop-assessment.json").read_bytes())
    if (assessment["run"] != noop.name or assessment["mode"] != "noop"
            or assessment.get("site", "attention") != site
            or len(assessment["wires"]) != 6
            or sorted(row["rank"] for row in assessment["ranks"]) != [0, 1]
            or any(len(row["receipts"]) != 6 for row in assessment["ranks"])):
        raise ValueError("no-op assessment identity or coverage failed")
    relative_inputs = copy_sealed_inputs(noop, target)
    for name in ("target/compose.yml", "run.sh"):
        path = target / name
        text = path.read_text()
        if text.count(noop.name + "-target") != 1:
            raise ValueError(f"ambiguous no-op container name in {name}")
        text = text.replace(noop.name, target.name)
        if name.endswith(".yml"):
            marker = f"{mode}: noop"
            if text.count(marker) != 1:
                raise ValueError("ambiguous no-op mode")
            text = text.replace(marker, f"{mode}: candidate")
        path.write_text(text)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / name)}  {target / name}\n" for name in relative_inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("noop", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--site", choices=("attention", "mlp"), default="attention")
    args = parser.parse_args()
    stage(args.noop.resolve(strict=True), args.target.resolve(strict=True), site=args.site)
