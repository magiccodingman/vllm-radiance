"""Install the opt-in QSA hooks only on the qualified source baseline."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
from textwrap import indent

INDEXER = "vllm/models/qwen4_exp/amd/qsa_indexer.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
QSA = "vllm/models/qwen4_exp/amd/qsa.py"
PLE = "vllm/models/qwen4_exp/amd/ple_layer.py"
BOUNDARY_IMPORT = "from vllm.radiance_qsa_backend import live_graph_boundary\n"
EXPECTED = {
    QSA: "c2006116eaa4037afe8ee11a51798c7e79f0f9f8d601f5be3889cc72a400db9f",
    PLE: "db0c2c01478ecc9c9d77043204022d656a08ffcd60aa54812e34a0ddca0d2642",
    INDEXER: "cf201533b24bce92a7900293c9441b535abb88d52fe39cd7fd51338fcdb2ddb7",
    RUNNER: "6bf1ce97129055d0921ec5d232c29da25971e9d78c42242ae1b8cf7bcb43f331",
}


def patch_indexer(source):
    start = source.index("        return qk.split(", source.index("    def project("))
    end = source.index("\n\n    def project_qk(", start)
    return source[:start] + source[start:end].replace(
        "        return qk.split(", "        projected = qk.split(", 1
    ) + """
        from vllm.radiance_qsa_backend import substitute

        return substitute(self, hidden_states, *projected)""" + source[end:]


def patch_runner(source):
    start = source.index("        # Run model.\n")
    end = source.index("        self.kv_connector.finish_forward()\n", start)
    return source[:start] + """        from vllm.radiance_qsa_backend import projection_scope

        with projection_scope(input_batch, batch_desc.cg_mode.name):
""" + indent(source[start:end], "    ") + source[end:]


def patch_qsa(source):
    names = ("qwen4_exp_qsa_with_output", "qwen4_exp_qsa_prepare_with_output")
    lines = source.splitlines(keepends=True)
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if tuple(node.name for node in nodes) != names:
        raise ValueError("live QSA callback anchors do not match")
    for node in reversed(nodes):
        start = node.lineno - 1
        signature = "".join(lines[start:node.body[0].lineno - 1])
        arguments = ", ".join(arg.arg for arg in node.args.args)
        inner = f"_{node.name}_live"
        lines[node.end_lineno:node.end_lineno] = [
            "\n\n", signature, f"    {inner}({arguments})\n",
        ]
        lines[start:start + 1] = ["@live_graph_boundary\n", lines[start].replace(node.name, inner, 1)]
    lines.insert(nodes[0].lineno - 1, BOUNDARY_IMPORT + "\n\n")
    return "".join(lines)


def patch_ple(source):
    anchor = "def qwen4_exp_ple_short_conv("
    if source.count(anchor) != 1:
        raise ValueError("live Engram callback anchor does not match")
    return source.replace(anchor, BOUNDARY_IMPORT + "\n\n@live_graph_boundary\n" + anchor)


def install(root):
    pending = {}
    for name, transform in ((INDEXER, patch_indexer), (RUNNER, patch_runner), (QSA, patch_qsa), (PLE, patch_ple)):
        path = root / name
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != EXPECTED[name]:
            raise ValueError(f"unsupported numerical backend source: {name}")
        updated = transform(raw.decode())
        compile(updated, str(path), "exec")
        pending[path] = updated
    for path, source in pending.items():
        path.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("purelib", type=Path)
    install(parser.parse_args().purelib)
