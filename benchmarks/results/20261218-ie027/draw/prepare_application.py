"""Offline R81 grading preflight. Never execute submissions or invoke Docker."""
import json
import sys
from pathlib import Path

from compare_application import collect, sha
from inspect_application import RUNNER, inspect, load_runner

IMAGE = "mcr.microsoft.com/dotnet/sdk@sha256:548d93f8a18a1acbe6cc127bc4f47281430d34a9e35c18afa80a8d6741c2adc3"


def prepare(root, direct, draft):
    evidence = inspect(root, direct, draft)
    if evidence != json.loads(Path(__file__).with_name("application-extraction.json").read_bytes()):
        raise ValueError("R94 extraction mismatch")
    grader = load_runner(root)
    suite, tasks = grader.load_tasks(root / "Suites/modern-dotnet-10-comprehensive-v2")
    if suite["defaultContainerImage"] != IMAGE:
        raise ValueError("grader image mismatch")
    by_id = {task.id: task for task in tasks}
    rows, _ = collect(direct)
    if len(rows) != 20 or len({r["task"] for r in rows}) != 20:
        raise ValueError("unexpected application panel")
    cases = []
    for i, row in enumerate(rows):
        task = by_id[row["task"]]
        if task.grader_kind != "dotnet-command" or "sealed" in task.tiers:
            raise ValueError("unexpected grader or scope")
        workspace = task.task_root / "workspace"
        target = workspace / task.response_target
        if not target.is_file() or workspace.resolve() not in target.resolve().parents:
            raise ValueError("invalid response target")
        files = {}
        for path in sorted(workspace.rglob("*")):
            if path.is_symlink():
                raise ValueError("unexpected workspace link")
            if path.is_file():
                files[path.relative_to(workspace).as_posix()] = sha(path.read_bytes())
        contract = [task.id, task.response_target, task.grader, files]
        cases.append(dict(index=i, workspace_files=len(files),
                          contract_sha256=sha(json.dumps(contract, sort_keys=True).encode()),
                          restore=any("<PackageReference" in p.read_text()
                                      for p in workspace.glob("*.csproj")),
                          empty_cutoff=row["finish"] == "length" and not row["response"]))
    return dict(graded=False, image=IMAGE, runner_sha256=RUNNER, cases=cases)


if __name__ == "__main__":
    print(json.dumps(prepare(*map(Path, sys.argv[1:])), indent=2))
