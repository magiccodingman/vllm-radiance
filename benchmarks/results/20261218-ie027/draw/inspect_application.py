"""Inspect R81 grader inputs without compiling, executing or grading submissions."""
import importlib.util
import json
import sys
from pathlib import Path

from compare_application import collect, sha

RUNNER = "151c95ae4ce486bfa621fbc71ea1a4f0c1a1d54e214fd0aa7c318c1b6443a1fd"


def load_runner(suite_root):
    runner = suite_root / "Authoring/run_openai_baseline.py"
    if sha(runner.read_bytes()) != RUNNER:
        raise ValueError("unexpected grader")
    spec = importlib.util.spec_from_file_location("r81_runner", runner)
    grader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = grader
    spec.loader.exec_module(grader)
    return grader


def inspect(suite_root, direct, draft):
    grader = load_runner(suite_root)
    receipt = json.loads(Path(__file__).with_name("application.json").read_bytes())
    arms = []
    for key, folder in (("direct", direct), ("draft", draft)):
        rows, digest = collect(folder)
        if digest != receipt["receipts"][key]:
            raise ValueError("capture mismatch")
        arms.append(rows)
    contracts = json.loads((direct / "clarified-contracts.json").read_bytes())
    results = []
    for i, (a, b) in enumerate(zip(*arms, strict=True)):
        if a["response"] != b["response"] or a["finish"] != b["finish"]:
            raise ValueError("arm mismatch")
        code = grader.extract_code(a["response"])
        blocks = grader.FENCE_RE.findall(grader.strip_thinking(a["response"]))
        if blocks and code != max(blocks, key=len).strip() + "\n":
            raise ValueError("unexpected extraction")
        declaration = contracts.get(a["task"])
        # Lexical observations only. Comments, strings and equivalent syntax
        # prevent this check from establishing compiler or grader acceptance.
        results.append(dict(index=i, finish=a["finish"], source_sha256=sha(code.encode()),
                            exact_declaration=" ".join(declaration.split()) in " ".join(code.split())
                            if declaration else None,
                            recognized_fences=len(blocks),
                            extracted_chars=len(code),
                            boundary_review=a["finish"] == "length"))
    return dict(graded=False, runner_sha256=RUNNER, cases=results)


if __name__ == "__main__":
    print(json.dumps(inspect(*map(Path, sys.argv[1:])), indent=2))
