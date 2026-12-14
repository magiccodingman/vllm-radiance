"""Prevent two committed-row observers from sharing one closure cell."""

import ast
import json
from pathlib import Path
import textwrap
import unittest
from unittest.mock import patch

import assess_qwen38_holdout_decoder as decoder
from assess_qwen38_holdout_rows import compare_scored_panel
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


    def test_first_verifier_packet_rejects_wrong_history_and_overlapping_later_rows(self):
        def row(position):
            return {"position": position, "token": position,
                    "hidden_sha256": "hidden", "logits_sha256": "logits"}

        serial = [{"step": i, "rows": [row(20 + i)]} for i in range(4)]
        grouped = [{"step": 0, "rows": [row(20)]},
                   {"step": 1, "scheduled": 4, "rows": [row(i) for i in range(21, 25)]},
                   {"step": 2, "scheduled": 4, "rows": [row(i) for i in range(25, 29)]}]
        frames = {i: i for i in range(4)}
        normalized = {"embedding": None, "layers": dict.fromkeys(range(64), "equal")}
        with (
            patch.object(decoder, "load_steps", side_effect=lambda _, mode, _rank:
                         serial if mode == "control" else grouped),
            patch.object(decoder, "read_frames", return_value=frames),
            patch.object(decoder, "normalized_frame", return_value=normalized),
        ):
            report = decoder.compare(None, 20, 0)
            self.assertEqual(report["later_grouped_steps_outside_output_window"], 1)
            self.assertEqual([r["context_position"] for r in report["rows"]], [20, 21, 22, 23])
            grouped[2]["rows"][0] = row(24)
            with self.assertRaisesRegex(ValueError, "overlapped"):
                decoder.compare(None, 20, 0)
            grouped[2]["rows"][0] = row(25)
            grouped[1]["rows"][0]["token"] = -1
            with self.assertRaisesRegex(ValueError, "identical accepted token history"):
                decoder.compare(None, 20, 0)

    def test_scored_panel_rejects_single_window_pass_and_late_score_divergence(self):
        receipt = json.loads(Path(__file__).with_name("qwen38-holdout-score-rows.json").read_bytes())
        target, verifier = [arm["cases"] for arm in receipt["arms"]]
        self.assertTrue(compare_scored_panel(target, target, target)["exact"])
        comparison = compare_scored_panel(target, verifier, target)
        self.assertFalse(comparison["exact"])
        for geometry, result in comparison["windows"].items():
            self.assertTrue(result["token_ids_exact"])
            self.assertEqual(result["differing_output_positions_zero_based"],
                             receipt["comparison"][geometry]["differing_output_positions_zero_based"])

        one_window = {"1/1": target["1/1"]}
        with self.assertRaisesRegex(ValueError, "geometry inventory"):
            compare_scored_panel(one_window, one_window, target)
        changed = dict(target, **{"24/4": dict(target["24/4"], prefix="wrong")})
        with self.assertRaisesRegex(ValueError, "history changed"):
            compare_scored_panel(target, changed, target)
        changed["24/4"] = dict(target["24/4"], score_rows=target["24/4"]["score_rows"][:-1])
        with self.assertRaisesRegex(ValueError, "incomplete score"):
            compare_scored_panel(target, changed, target)


if __name__ == "__main__":
    unittest.main()
