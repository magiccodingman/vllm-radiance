#!/usr/bin/env python3
"""Verify the installed raw completion frontend opts structured requests into grammar."""

import argparse
import ast
from pathlib import Path
import sysconfig
from types import SimpleNamespace


def check(path: Path) -> None:
    tree = ast.parse(path.read_text(), filename=str(path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "self.engine_client.generate"
    ]
    if len(calls) != 1:
        raise AssertionError(f"Expected one raw completion engine call, found {len(calls)}")
    argument = next((kw.value for kw in calls[0].keywords if kw.arg == "reasoning_ended"), None)
    if argument is None:
        raise AssertionError("Raw completions do not set the engine reasoning state")
    expression = compile(ast.Expression(argument), str(path), "eval")
    for structured, expected in ((object(), True), (None, None)):
        namespace = {"sampling_params": SimpleNamespace(structured_outputs=structured)}
        if eval(expression, {"__builtins__": {}}, namespace) is not expected:
            raise AssertionError(f"Unexpected reasoning override for structured={structured is not None}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=Path(sysconfig.get_path("purelib")) / "vllm/entrypoints/openai/completion/serving.py",
    )
    args = parser.parse_args()
    check(args.source)
    print("Raw completion grammar frontend: PASS")


if __name__ == "__main__":
    main()
