"""Grade changed December application responses in the pinned private suite."""
import json
from pathlib import Path
import sys
import threading

from compare_application import collect, sha
from inspect_application import load_runner
from prepare_application import IMAGE, prepare


def grade(root, candidate):
    manifest = prepare(root, root / "direct", root / "draft")
    raw = (root / "application-preflight.json").read_bytes()
    if sha(raw) != "5c3e552e0e04cff33c936edaee17df8c519bc176a92e20d44fa3b5fe24a175b0" or manifest != json.loads(raw):
        raise ValueError("Unexpected grading contract")
    grader = load_runner(root)
    _, tasks = grader.load_tasks(root / "Suites/modern-dotnet-10-comprehensive-v2")
    by_id = {t.id: t for t in tasks}
    previous, _ = collect(root / "draft")
    rows, digest = collect(candidate)
    changes = []
    for i, (old, new) in enumerate(zip(previous, rows, strict=True)):
        if old["response"] == new["response"] and old["finish"] == new["finish"]:
            continue
        if new["status"] != "pending-grade" or new["required_image"] != IMAGE or not new["response"]:
            raise ValueError("Not a completed grading input")
        task = by_id[new["task"]]
        result = grader.grade_code(task, new["response"], IMAGE, threading.Semaphore(1))
        with (candidate / f"{i}.private").open("x") as f:
            json.dump(result, f)
        if result.get("exitCode") in (125, 126, 127) or result["status"] not in ("passed", "failed"):
            raise ValueError("Grading infrastructure failure")
        fields = ("passed", "status", "failureKind", "exitCode", "durationMilliseconds")
        changes.append(dict(index=i, contract_sha256=manifest["cases"][i]["contract_sha256"],
                            finish=new["finish"], response_sha256=sha(new["response"].encode()),
                            source_sha256=sha(grader.extract_code(new["response"]).encode()),
                            original_source_sha256=sha(grader.extract_code(old["response"]).encode()),
                            grade={k: result[k] for k in fields}))
    return dict(records_sha256=digest, image=IMAGE, changes=changes)


if __name__ == "__main__":
    print(json.dumps(grade(Path.cwd(), Path(sys.argv[1])), indent=2))
