"""Prevent two committed-row observers from sharing one closure cell."""

import ast
import textwrap
import unittest

from stage_qwen38_gate17 import NORM_HOOK, specialize_probe


class ProbeScopeTest(unittest.TestCase):
    def test_norm_and_gate_hooks_compose_without_reusing_names(self):
        hooks = [specialize_probe(NORM_HOOK, position, layer)
                 for position, layer in ((17, 14), (18, 10), (22, 1))]
        source = "def observe():\n" + "".join(
            textwrap.indent(textwrap.dedent(hook), "    ") for hook in hooks
        )
        tree = ast.parse(source)
        reader_names = {"save_norm_inputs", "observe_norm", "observe_gate"}
        names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        for position, layer in ((17, 14), (18, 10), (22, 1)):
            suffix = f"_p{position}_l{layer}"
            self.assertTrue({name + suffix for name in reader_names} <= names)
        self.assertFalse(reader_names & names)
        self.assertIn('("control", [18])', hooks[1])
        self.assertIn('gate18-l10', hooks[1])
        self.assertIn('norm18-l10', hooks[1])
        self.assertIn('(\"mtp\", [21, 22, 23, 24])', hooks[2])
        self.assertIn('(\"control\", [22])', hooks[2])


if __name__ == "__main__":
    unittest.main()
