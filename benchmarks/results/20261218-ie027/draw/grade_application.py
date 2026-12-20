"""Grade byte-matched R81 pairs once each using the unchanged private runner."""
import json
from pathlib import Path
import sys
import threading

from compare_application import collect
from inspect_application import load_runner
from prepare_application import IMAGE, prepare


def main(root, direct, draft, output):
    manifest = prepare(root, direct, draft)
    if manifest != json.loads(Path(__file__).with_name("application-preflight.json").read_bytes()):
        raise ValueError("R104 contract mismatch")
    grader = load_runner(root)
    _, tasks = grader.load_tasks(root / "Suites/modern-dotnet-10-comprehensive-v2")
    by_id = {t.id: t for t in tasks}
    rows, _ = collect(direct)
    output.mkdir(mode=0o700)
    with (output / "grades.jsonl").open("x") as receipt:
        for case, row in zip(manifest["cases"], rows, strict=True):
            index = case["index"]
            if case["empty_cutoff"]:
                raise ValueError("Unexpected empty response")
            result = grader.grade_code(by_id[row["task"]], row["response"], IMAGE, threading.Semaphore(1))
            (output / f"{index}.private").write_text(json.dumps(result))
            if result.get("exitCode") in (125, 126, 127):
                result.update(status="error", failureKind="docker-infrastructure")
            fields = ("passed", "status", "failureKind", "exitCode", "durationMilliseconds")
            record = {k: result[k] for k in fields}
            record.update(index=index, contract_sha256=case["contract_sha256"],
                          finish=row["finish"])
            print(json.dumps(record), file=receipt, flush=True)
            print(index, record["status"], record["failureKind"], flush=True)
            if result["status"] == "error":
                raise SystemExit(2)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
