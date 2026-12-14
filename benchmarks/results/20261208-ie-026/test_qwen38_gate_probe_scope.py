"""Prevent two committed-row observers from sharing one closure cell."""

import ast
import json
import tempfile
from pathlib import Path
import textwrap
import unittest
from unittest.mock import patch

import assess_qwen38_holdout_decoder as decoder
from assess_qwen38_natural_oracle import compare as compare_natural, load_arm
from assess_qwen38_serial_gdn_routes import classify_beta_ablation
from qwen38_mtp_wire_capture import STATS, digest
import check_qwen38_holdout_prefix as collector
from assess_qwen38_holdout_rows import compare_scored_panel
from qwen38_sample_boundary import stage as stage_sample_boundary
from stage_qwen38_later_norm_apply import contract as later_norm_contract
from stage_qwen38_later_paged_apply import contract as later_paged_contract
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

    def test_natural_logprobs_use_only_common_history(self):
        target = {"ids": list(range(48)), "top": [{"token": -1.0}] * 48,
                  "chosen": [-1.0] * 48}
        other = {key: list(values) for key, values in target.items()}
        other["ids"][13] = 99
        other["top"][14] = {"other": -2.0}
        other["chosen"][13] = -6.0
        result = compare_natural(target, other)
        self.assertEqual(result["common_prefix_tokens"], 13)
        self.assertEqual(result["first_token_difference"], 13)
        self.assertIsNone(result["first_top_logprobs_difference_on_common_history"])
        self.assertEqual(result["max_chosen_logprob_delta_on_common_tokens"], 0)
        other["top"][13] = {"other": -2.0}
        self.assertEqual(compare_natural(target, other)[
            "first_top_logprobs_difference_on_common_history"], 13)

    def test_natural_arm_rejects_a_token_trace_with_stale_wire_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = {"ids": [1], "top": [{"token": -1.0}], "chosen": [-1.0]}
            result = {"ids": digest(trace["ids"])}
            wire = {"metrics": dict.fromkeys(STATS, 0),
                    "cases": {"fixture": {"repeat_exact": True,
                                          "result": result, "repeat": result}}}
            private = {"fixture": {"initial": trace, "repeat": trace}}
            (root / "control.json").write_text(json.dumps(wire))
            (root / "control.private.json").write_text(json.dumps(private))
            self.assertEqual(load_arm(root, "control", speculative=False)[1], {"fixture": trace})
            trace["ids"] = [2]
            (root / "control.private.json").write_text(json.dumps(private))
            with self.assertRaisesRegex(ValueError, "authenticate token trace"):
                load_arm(root, "control", speculative=False)

    def test_beta_ablation_does_not_pass_on_output_alone(self):
        receipt = json.loads(Path(__file__).with_name("qwen38-focal-beta-ablation.json").read_bytes())
        self.assertEqual(classify_beta_ablation(receipt),
                         {"output_exact": True, "next_state_exact": False, "exact": False})
        for rank in receipt["ranks"]:
            rank["result"]["serial_replay"]["verifier_state_exact"] = True
        self.assertTrue(classify_beta_ablation(receipt)["exact"])
        receipt["ranks"][1]["result"]["r4d"]["4"]["verifier_state_exact"] = False
        with self.assertRaisesRegex(ValueError, "failed to reproduce"):
            classify_beta_ablation(receipt)

    def test_live_candidate_collector_retains_failed_later_window(self):
        prompt_ids, ids = [50, 51], list(range(40))
        serial = {"ids": ids, "top": [0, 1]}
        stock = {"ids": ids, "top": [0, 2]}
        key = collector.digest(collector.FIXTURES[2])
        cases = {}
        responses = []
        metrics = dict.fromkeys(collector.STATS, 1)
        for offset, width in collector.GEOMETRIES:
            scores = [{"token": index} for index in range(width)]
            cases[f"{offset}/{width}"] = {
                "prefix": collector.digest(prompt_ids + ids[:offset]),
                "ids": collector.digest(ids[offset:offset + width]),
                "scores": collector.digest(scores),
                "score_rows": [collector.digest(row) for row in scores],
            }
            observed = scores if offset != 24 else [*scores[:-1], {"token": -1}]
            response = {"ids": ids[offset:offset + width], "scores": observed}
            responses.extend([(response, metrics)] * 2)
            if (offset, width) == (1, 4):
                marked = {"ids": response["ids"],
                          "scores": [scores[0], {"token": -2}, *scores[2:]]}
                responses.extend([(marked, metrics), (response, metrics)])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode, wire in (("control", serial), ("mtp", stock)):
                (root / f"{mode}.private.json").write_text(json.dumps({
                    key: {"initial": wire, "repeat": wire},
                }))
            reference = root / "reference.json"
            reference.write_text(json.dumps({"arms": [{
                "mode": "control", "fixture": key, "natural_exact": True, "cases": cases,
            }]}))
            output = root / "candidate.json"
            with (
                patch.object(collector, "metric_counts", side_effect=[
                    dict.fromkeys(collector.STATS, 0), metrics,
                ]),
                patch.object(collector, "complete", return_value=(None, serial)),
                patch.object(collector, "post", return_value={"tokens": prompt_ids}),
                patch.object(collector, "completion", return_value={"ids": ids[:4]}),
                patch.object(collector, "measured_completion", side_effect=responses) as measure,
            ):
                collector.run("mtp", output, root, True, reference, marked_window="1/4")
                self.assertEqual([call.args[-1] for call in measure.call_args_list
                                  if len(call.args) == 3], ["ie026-native-verifier"])
            receipt = json.loads(output.read_bytes())

        self.assertTrue(receipt["candidate_vs_serial_natural_exact"])
        self.assertFalse(receipt["natural_exact"])
        panel = receipt["candidate_vs_serial"]
        self.assertFalse(panel["exact"])
        self.assertEqual(panel["windows"]["24/4"]["differing_output_positions_zero_based"], [27])
        marked = receipt["marked_window_vs_serial"]
        self.assertFalse(marked["exact"])
        self.assertTrue(panel["windows"]["1/4"]["score_stream_exact"])
        self.assertEqual(marked["windows"]["1/4"]["differing_output_positions_zero_based"], [2])

    def test_sampler_observer_requires_one_native_call_anchor(self):
        anchor = "            sampler_output = self._sample(logits, spec_decode_metadata)"
        source = "def run(self, scheduler_output, logits, spec_decode_metadata):\n    if True:\n        if True:\n"
        staged = stage_sample_boundary(source + anchor)
        self.assertIn("sampler_output = observe_ie026_sample(", staged)
        self.assertIn("self, scheduler_output, logits, spec_decode_metadata", staged)
        for invalid in (source, source + anchor + "\n" + anchor):
            with self.assertRaisesRegex(ValueError, "anchor drift"):
                stage_sample_boundary(invalid)

    def test_paged_contract_rejects_changed_cache_and_unmatched_shadow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ("control", "mtp"):
                (root / "capture" / mode).mkdir(parents=True)
                for rank in (0, 1):
                    for pos in (13, 14):
                        core = dict(inputs=["query"], logical_cache={"keys": "same"},
                                    output=["serial" if mode == "control" else "grouped"])
                        if mode == "mtp":
                            core["paged_shadow"] = ["serial"]
                        receipt = dict(rank=rank, position=pos,
                                       packet=[pos] if mode == "control" else [12, 13, 14, 15],
                                       stages={"qkv": "same", "core": core})
                        path = root / "capture" / mode / f"later-attention-p{pos}-rank{rank}.json"
                        path.write_text(json.dumps(receipt))
            self.assertEqual(set(later_paged_contract(root)[1]), {13, 14})
            path = root / "capture/mtp/later-attention-p14-rank1.json"
            receipt = json.loads(path.read_bytes())
            core = receipt["stages"]["core"]
            for key, wrong in (("logical_cache", {"keys": "drift"}),
                               ("paged_shadow", ["unverified"])):
                original = core[key]
                core[key] = wrong
                path.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, "unproven"):
                    later_paged_contract(root)
                core[key] = original

    def test_norm_contract_rejects_reference_divergence_and_missing_rank(self):
        reference = Path(__file__).with_name("qwen38-holdout-later-norm-attention.json")
        receipt = json.loads(reference.read_bytes())
        self.assertEqual(set(later_norm_contract(receipt)), {0, 1})
        receipt["normalization_shadow"][0]["fixed_row"]["mtp"]["single_vs_fp64_words"] = 1
        with self.assertRaisesRegex(ValueError, "unverified"):
            later_norm_contract(receipt)
        receipt = json.loads(reference.read_bytes())
        receipt["normalization_shadow"].pop()
        with self.assertRaisesRegex(ValueError, "requires two ranks"):
            later_norm_contract(receipt)


if __name__ == "__main__":
    unittest.main()
