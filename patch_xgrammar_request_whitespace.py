"""Honor the per-request XGrammar compact JSON opt-in on vLLM 0.34."""
import argparse
import sysconfig
import ast
from pathlib import Path


BACKEND = "backend_xgrammar.py"
MANAGER = "__init__.py"
REPLACEMENTS = {
    BACKEND: [
        (
            "        stop_token_ids: set[int] | None = None,\n    ) -> StructuredOutputGrammar:",
            "        stop_token_ids: set[int] | None = None,\n"
            "        *,\n        request_disable_any_whitespace: bool = False,\n"
            "    ) -> StructuredOutputGrammar:",
        ),
        (
            '        separators = (",", ":") if self.disable_any_whitespace else None',
            "        compact_json = self.disable_any_whitespace or request_disable_any_whitespace\n"
            '        separators = (",", ":") if compact_json else None',
        ),
        ("any_whitespace=not self.disable_any_whitespace,", "any_whitespace=not compact_json,"),
    ],
    MANAGER: [
        (
            "            return self.backend.compile_grammar(\n"
            "                request_type, grammar_spec, stop_token_ids=stop_token_ids\n"
            "            )",
            "            if isinstance(self.backend, XgrammarBackend):\n"
            "                return self.backend.compile_grammar(\n"
            "                    request_type, grammar_spec, stop_token_ids=stop_token_ids,\n"
            "                    request_disable_any_whitespace=struct_request.params.disable_any_whitespace,\n"
            "                )\n"
            "            return self.backend.compile_grammar(\n"
            "                request_type, grammar_spec, stop_token_ids=stop_token_ids\n"
            "            )",
        ),
    ],
}


def patched_files(root):
    """Validate both source files before changing either one."""
    candidate = {}
    for name, replacements in REPLACEMENTS.items():
        path = root / name
        code = path.read_text()
        marker = "request_disable_any_whitespace"
        if marker not in code:
            for old, new in replacements:
                expected = 2 if old.startswith("any_whitespace=") else 1
                if name == MANAGER and old not in code:
                    # Newer managers select a backend per request and pass it
                    # into the static grammar compiler.
                    old = old.replace("self.backend", "backend")
                    new = new.replace("self.backend", "backend")
                if code.count(old) != expected:
                    raise ValueError(f"Unexpected {name} source for: {old.splitlines()[0]}")
                code = code.replace(old, new)
        elif name == BACKEND and code.count("any_whitespace=not compact_json") != 2:
            raise ValueError("Incomplete backend request whitespace patch")
        elif name == MANAGER and "struct_request.params.disable_any_whitespace" not in code:
            raise ValueError("Incomplete manager request whitespace patch")
        ast.parse(code, filename=str(path))
        candidate[path] = code
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(sysconfig.get_paths()["purelib"]) / "vllm/v1/structured_output")
    args = parser.parse_args()
    for path, code in patched_files(args.root).items():
        path.write_text(code)


if __name__ == "__main__":
    main()
