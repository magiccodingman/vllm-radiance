"""Reject attention conclusions from unmatched positions or drifted references."""
import json
import shutil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/results/20261208-ie-026"))

from assess_qwen38_attention_substitution import (
    assess_intermediate_state, audit_state_progression, audit_verifier_window, compare_family,
    compare_intermediate_arms,
)
from assess_qwen38_attention_trace import compare
from check_qwen38_control_fidelity import assess_toggle, qualify_layer7_control
from stage_qwen38_attention_trace import stage_batched_verifier


class PagedFamilyStageTests(unittest.TestCase):
    SOURCE = (
        "def observer():\n"
        "    try:\n"
        "        with stack:\n"
        "            yield\n"
        "    finally:\n"
        "        ACTIVE.reset(handle)\n"
    )

    def test_heldout_binding_is_focal_and_preserves_archived_route(self):
        archived = stage_batched_verifier(self.SOURCE)
        heldout = stage_batched_verifier(self.SOURCE, heldout_layers=(35, 39))
        compile(heldout, "<held-out verifier>", "exec")
        self.assertIn('14 in frame["positions"]', archived)
        self.assertIn("return result.reshape_as(output)", archived)
        self.assertIn("intervene = step == 1", heldout)
        self.assertIn("indices != [0, 1, 2, 3]", heldout)
        self.assertIn("full_layers = (35, 39)", heldout)
        self.assertIn("replacement[0].copy_", heldout)
        self.assertIn("torch.equal(replacement[1:], output[1:])", heldout)
        self.assertNotIn('frame["states"]', heldout)

    def test_heldout_rejects_invalid_layer_sets(self):
        for layers in ((31,), (36,), (39, 35), (35, 35), (67,)):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "layer inventory"):
                stage_batched_verifier(self.SOURCE, heldout_layers=layers)


class AttentionTraceGateTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.frozen = {"wire": {"candidate_sha256": "wire", "fixture_digest": "fixture"}}
        for arm in ("control", "mtp"):
            self.write(f"{arm}.json", dict(
                unmarked_stock_exact=True, archive={"mtp": {"wire_exact": arm == "mtp"}},
                candidate_sha256="wire", fixture_digest="fixture",
            ))
            for rank in (0, 1):
                directory = f"capture/{arm}"
                positions = [14] if arm == "control" else [13, 14]
                steps = dict(rank=rank, step=1, positions=positions)
                layers = {str(i): ["other"] * (len(positions) - 1) + ["same" if i < 3 else arm]
                          for i in range(4)}
                stages = {site: {"inputs": ["same"], "output": [arm]}
                          for site in ("qkv", "core", "output")}
                self.write(f"{directory}/layers-rank{rank}.jsonl", dict(steps, layers=layers))
                self.write(f"{directory}/gdn0-rank{rank}.jsonl",
                           dict(steps, states={"layer3_attention": stages}))
        (self.root / "target").mkdir()
        (self.root / "target/image-id.txt").write_text("synthetic")

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) + "\n")

    def test_focal_position_aligns_across_batches(self):
        result = compare(self.root, self.frozen)
        self.assertEqual([r["rank"] for r in result["results"]], [0, 1])
        self.assertEqual(result["results"][0]["attention"]["qkv"], {"inputs": True, "output": False})
        self.assertFalse(result["kv_history_verified"])

    def test_observation_must_bind_same_scheduler_step(self):
        relative = "capture/mtp/gdn0-rank1.jsonl"
        row = json.loads((self.root / relative).read_text())
        self.write(relative, dict(row, step=2))
        with self.assertRaisesRegex(ValueError, "same execution"):
            compare(self.root, self.frozen)

    def test_frozen_intervention_wire_cannot_drift(self):
        self.frozen["wire"]["candidate_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Frozen intervention wire"):
            compare(self.root, self.frozen)

    def test_cache_scope_rejects_absent_logical_history(self):
        with self.assertRaisesRegex(ValueError, "Logical K/V history"):
            compare(self.root, self.frozen, require_cache=True)

    def test_logical_history_flags_row_and_scale_drift(self):
        for arm in ("control", "mtp"):
            for rank in (0, 1):
                relative = f"capture/{arm}/gdn0-rank{rank}.jsonl"
                row = json.loads((self.root / relative).read_text())
                cache = dict(length=15, block_size=16, scales=[1.0, 1.0],
                             keys=["key"] * 15, values=["value"] * 15)
                if arm == "mtp":
                    cache["block_size"] = 32
                    if rank == 1:
                        cache["values"][13] = "different"
                        cache["scales"][1] = 0.5
                row["states"]["layer3_logical_kv"] = cache
                self.write(relative, row)
        result = compare(self.root, self.frozen, require_cache=True)
        self.assertTrue(result["kv_history_verified"])
        left, right = (row["cache"] for row in result["results"])
        self.assertEqual(left["block_size"], [16, 32])
        self.assertTrue(left["scales_exact"])
        self.assertEqual(left["unequal_values"], [])
        self.assertEqual(right["unequal_keys"], [])
        self.assertEqual(right["unequal_values"], [13])
        self.assertFalse(right["scales_exact"])

    def test_prefix_replay_requires_equal_history_and_stock_mtp_match(self):
        for arm in ("control", "mtp"):
            for rank in (0, 1):
                relative = f"capture/{arm}/gdn0-rank{rank}.jsonl"
                row = json.loads((self.root / relative).read_text())
                row["states"]["layer3_logical_kv"] = dict(
                    length=15, block_size=2048, scales=[1.0, 1.0], keys=["k"] * 15, values=["v"] * 15)
                if arm == "mtp":
                    row["states"]["layer3_prefix_replay"] = dict(
                        focal_query_row=0, stock="mtp", cache_backed="control",
                        explicit_stock_exact=True, changed_words=1, paged="control",
                        fp64_relative_l2={"stock_mtp": 0.01, "cache_backed_prefix": 0.002, "paged": 0.004})
                self.write(relative, row)
        result = compare(self.root, self.frozen, require_prefix_replay=True)
        self.assertTrue(result["results"][1]["prefix_replay"]["cache_backed_matches_target_only"])
        self.assertTrue(result["results"][1]["prefix_replay"]["paged_matches_target_only"])
        self.assertEqual(result["results"][1]["prefix_replay"]["fp64_relative_l2"]["paged"], 0.004)
        errors = row["states"]["layer3_prefix_replay"]["fp64_relative_l2"]
        errors["paged"] = float("inf")
        self.write(relative, row)
        with self.assertRaisesRegex(ValueError, "Invalid FP64"):
            compare(self.root, self.frozen, require_prefix_replay=True)
        errors["paged"] = 0.004
        row["states"]["layer3_prefix_replay"]["stock"] = "different"
        self.write(relative, row)
        with self.assertRaisesRegex(ValueError, "stock MTP output"):
            compare(self.root, self.frozen, require_prefix_replay=True)
        row["states"]["layer3_logical_kv"]["keys"][0] = "different"
        self.write(relative, row)
        with self.assertRaisesRegex(ValueError, "identical captured cache history"):
            compare(self.root, self.frozen, require_prefix_replay=True)

    def test_family_observer_requires_frozen_fidelity(self):
        reference = self.root / "frozen"
        shutil.copytree(self.root, reference)
        for arm in ("control", "mtp"):
            for rank in (0, 1):
                relative = f"capture/{arm}/gdn0-rank{rank}.jsonl"
                row = json.loads((self.root / relative).read_text())
                stages = row["states"]["layer3_attention"]
                row["states"]["attention_family"] = {"7": stages, "11": stages}
                self.write(relative, row)
        rows = compare_family(self.root, reference)
        self.assertEqual(rows[1]["layers"]["7"]["core"], {"inputs": True, "output": False})
        row["states"]["layer3_attention"]["core"]["inputs"] = ["changed"]
        self.write(relative, row)
        with self.assertRaisesRegex(ValueError, "changed the focal witness"):
            compare_family(self.root, reference)

    def test_toggle_rejects_worker_admission_drift(self):
        arms = ("off", "on", "on", "off")
        responses = [dict(arm=arm, sha256="same", matches_frozen=True,
                          versus_archive={"ids": {"exact": True}})
                     for arm in ("before", *arms, "after")]
        (self.root / "fidelity.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in responses))
        for rank in (0, 1):
            common = [dict(rank=rank, step=step, positions=[14]) for step in range(4)]
            layers = [dict(row, layers={"3": ["same"]}) for row in common]
            states = [dict(row, states={"attention_family":
                           {layer: dict.fromkeys(("qkv", "core", "output"), {})
                            for layer in ("7", "11")}} if arm == "on" else {})
                      for row, arm in zip(common, arms, strict=True)]
            for label, records in (("gdn0", states), ("layers", layers)):
                trace = self.root / f"capture/control/{label}-rank{rank}.jsonl"
                trace.write_text("".join(json.dumps(row) + "\n" for row in records))
        self.assertTrue(assess_toggle(self.root)["on_frozen_exact"])
        states[1]["states"] = {}
        trace = self.root / "capture/control/gdn0-rank1.jsonl"
        trace.write_text("".join(json.dumps(row) + "\n" for row in states))
        with self.assertRaisesRegex(ValueError, "did not match the requested toggle"):
            assess_toggle(self.root)

    def test_layer7_cache_toggle_preserves_frozen_decoder_and_rejects_off_capture(self):
        arms = ("off", "on", "on", "off")
        responses = [dict(arm=arm, sha256="same", matches_frozen=True,
                          versus_archive={"ids": {"exact": True}})
                     for arm in ("before", *arms, "after")]
        (self.root / "fidelity.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in responses))
        cache = {
            "layer7_logical_kv": dict(length=15, scales=[1.0, 1.0],
                                      keys=["k"] * 15, values=["v"] * 15),
            "layer7_cache_geometry": dict(query_rows=1, focal_local_row=0, sequence_length=15),
        }
        family = {layer: dict.fromkeys(("qkv", "core", "output"), {})
                  for layer in ("7", "11")}
        for rank in (0, 1):
            common = [dict(rank=rank, step=step, positions=[14]) for step in range(4)]
            layers = [dict(row, layers={"3": ["same"]}) for row in common]
            states = [dict(row, states={"attention_family": family} if arm == "on" else {})
                      for row, arm in zip(common, arms, strict=True)]
            for label, records in (("gdn0", states), ("layers", layers)):
                (self.root / f"capture/control/{label}-rank{rank}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in records))
        frozen = assess_toggle(self.root)
        for rank in (0, 1):
            path = self.root / f"capture/control/gdn0-rank{rank}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for step in (1, 2):
                rows[step]["states"].update(cache)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.assertTrue(qualify_layer7_control(self.root, frozen)["on_frozen_exact"])
        rows[0]["states"].update(cache)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "did not follow the toggle"):
            qualify_layer7_control(self.root, frozen)

    def test_family_reuse_binds_target_decoder_history(self):
        reference = self.root / "frozen"
        shutil.copytree(self.root, reference)
        toggle = self.root / "toggle"
        shutil.copytree(reference, toggle)
        arms = ("off", "on", "on", "off")
        responses = [dict(arm=arm, sha256="same", matches_frozen=True,
                          versus_archive={"ids": {"exact": True}})
                     for arm in ("before", *arms, "after")]
        (toggle / "fidelity.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in responses))
        for rank in (0, 1):
            target = toggle / "capture/control"
            mtp = self.root / "capture/mtp"
            state_name = f"gdn0-rank{rank}.jsonl"
            layer_name = f"layers-rank{rank}.jsonl"
            for folder in (target, mtp):
                path = folder / state_name
                row = json.loads(path.read_text())
                family = {layer: row["states"]["layer3_attention"] for layer in ("7", "11")}
                if folder == mtp:
                    row["states"]["attention_family"] = family
                    path.write_text(json.dumps(row) + "\n")
                else:
                    states = [dict(row, step=i + 10,
                                   states=dict(row["states"], attention_family=family)
                                   if arm == "on" else row["states"])
                              for i, arm in enumerate(arms)]
                    path.write_text("".join(json.dumps(state) + "\n" for state in states))
                    layers_path = target / layer_name
                    layer = json.loads(layers_path.read_text())
                    records = [dict(layer, step=i + 10) for i in range(len(arms))]
                    layers_path.write_text("".join(json.dumps(record) + "\n" for record in records))
        result = compare_family(self.root, reference, target_toggle=toggle)
        self.assertEqual(result[1]["layers"]["7"]["core"], {"inputs": True, "output": False})
        records[1]["layers"]["3"] = ["drift"]
        layers_path.write_text("".join(json.dumps(record) + "\n" for record in records))
        with self.assertRaisesRegex(ValueError, "changed the decoder layer history"):
            compare_family(self.root, reference, target_toggle=toggle)

    def test_state_progression_distinguishes_consumed_entry_and_whole_slot(self):
        reference = self.root / "frozen"
        shutil.copytree(self.root, reference)

        def write(folder, bad_step=False):
            for rank in (0, 1):
                records = []
                for step, position, accepted in ((1, 14, 1), (4, 26, 4)):
                    slots = ["a", "b", "c", "d"]
                    if folder == self.root:
                        slots[1 if position == 14 else 0] = "other"
                    records.append(dict(
                        rank=rank, positions=[position], step=step + int(bad_step),
                        states={"r4d_verifier": dict(accepted=[accepted], conv_columns=6,
                                                   conv_slot=folder.name if position == 14 else "same",
                                                   recurrent_slots=slots)},
                        rows={"convolution_operands": ["same"]},
                    ))
                path = folder / f"capture/mtp/gdn0-rank{rank}.jsonl"
                path.write_text("".join(json.dumps(row) + "\n" for row in records))

        write(self.root)
        write(reference)
        rows = audit_state_progression(self.root, reference)["observations"]
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["recurrent_entry_exact"] for row in rows))
        self.assertEqual(rows[0]["recurrent_slot_equality"], [True, False, True, True])
        self.assertFalse(rows[0]["whole_convolution_slot_exact"])
        self.assertEqual(rows[1]["recurrent_slot_equality"], [False, True, True, True])
        write(reference, bad_step=True)
        with self.assertRaisesRegex(ValueError, "Verifier step changed"):
            audit_state_progression(self.root, reference)

    def test_verifier_window_reports_score_drift_and_rejects_schedule_drift(self):
        reference = self.root / "frozen"
        shutil.copytree(self.root, reference)
        endpoints = [dict(rank=rank, step=step, position=14 + step)
                     for rank in (0, 1) for step in (0, 2)]
        for rank in (0, 1):
            rows = [dict(rank=rank, step=step, scheduled=1,
                         rows=[dict(position=14 + step, token=42,
                                    hidden_sha256="hidden", logits_sha256="logits")])
                    for step in range(3)]
            relative = f"capture/mtp/rank{rank}.jsonl"
            (reference / relative).write_text("".join(json.dumps(row) + "\n" for row in rows))
            rows[1]["rows"][0]["logits_sha256"] = "changed"
            (self.root / relative).write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = audit_verifier_window(self.root, reference, endpoints)
        self.assertFalse(result[1]["all_retained_records_exact"])
        self.assertTrue(result[1]["state_interval"][1]["hidden_exact"])
        self.assertFalse(result[1]["state_interval"][1]["logits_exact"])
        rows[1]["scheduled"] = 2
        (self.root / relative).write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "schedule or token identity changed"):
            audit_verifier_window(self.root, reference, endpoints)

    def test_added_state_observation_requires_original_state_and_full_trace(self):
        reference = self.root / "frozen"
        shutil.copytree(self.root, reference)
        for rank in (0, 1):
            positions = (13, 14, 18, 22, 26)
            trace = [dict(rank=rank, step=step, scheduled=1,
                          rows=[dict(position=position, token=42,
                                     hidden_sha256="hidden", logits_sha256="logits")])
                     for step, position in enumerate(positions)]
            state = [
                dict(rank=rank, step=step, positions=[positions[step]],
                     rows={"convolution_operands": ["operand"]},
                     states={"r4d_verifier": dict(accepted=[accepted], conv_columns=6,
                                                 conv_slot="conv", recurrent_slots=list("abcd"))})
                for step, accepted in ((1, 1), (2, 2), (3, 3), (4, 4))
            ]
            for folder, records in ((self.root, state), (reference, [state[0], state[-1]])):
                directory = folder / "capture/mtp"
                (directory / f"rank{rank}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in trace))
                (directory / f"gdn0-rank{rank}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in records))
        result = assess_intermediate_state(self.root, reference)
        self.assertEqual([row["recurrent_input_slot_offset"] for row in result["intermediate_state"]],
                         [1, 2, 1, 2])
        paired = self.root / "paired"
        shutil.copytree(self.root, paired, ignore=shutil.ignore_patterns("frozen"))
        path = paired / "capture/mtp/gdn0-rank1.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["states"]["r4d_verifier"]["recurrent_slots"][0] = "unused-changed"
        rows[1]["states"]["r4d_verifier"]["conv_slot"] = "physical-changed"
        rows[2]["states"]["r4d_verifier"]["recurrent_slots"][2] = "consumed-changed"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        audit = compare_intermediate_arms(self.root, reference, paired, reference)
        step_two, step_three = audit["comparison"][2:]
        self.assertEqual(step_two["recurrent_slots_exact"], [False, True, True, True])
        self.assertFalse(step_two["whole_convolution_slot_exact"])
        self.assertTrue(step_two["consumed_recurrent_exact"])
        self.assertTrue(step_two["consumed_convolution_operands_exact"])
        self.assertFalse(step_three["consumed_recurrent_exact"])
        trace[2]["rows"][0]["logits_sha256"] = "changed"
        (reference / "capture/mtp/rank1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trace))
        with self.assertRaisesRegex(ValueError, "changed a frozen verifier record"):
            assess_intermediate_state(self.root, reference)


class StagedBatchedVerifierTests(unittest.TestCase):
    """Run the emitted observer with CPU stand-ins for the installed attention API."""

    def exercise(self, *, positions=(14,), indices=(0,), count=64, tp=2,
                 geometry=None, hits=tuple(range(3, 64, 4))):
        from contextlib import contextmanager, ExitStack
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from stage_qwen38_attention_trace import stage_batched_verifier

        class Tensor:
            dtype = "bf16"
            shape = (4, 2, 8)
            def view(self, *shape): return self
            def reshape_as(self, original): return self

        class Seq(list):
            def tolist(self): return list(self)
            def new_tensor(self, values): return values

        class Table:
            shape = (1, 1)
            def repeat(self, n, axis): return (n, axis)

        class RocmAttentionImpl:
            num_kv_heads = 1
            head_size = 8
            kv_cache_dtype = "fp8"
            sinks = alibi_slopes = None
            sliding_window = (0,)
            scale = 0.5

        class Qwen3NextAttention:
            pass

        active = {}
        modules = {}
        for i in range(count):
            def register(hook, key=i):
                active[key] = hook
                return SimpleNamespace(remove=lambda: active.pop(key))
            attention = Qwen3NextAttention()
            attention.attn = SimpleNamespace(layer_name=i, register_forward_hook=register,
                                             impl=RocmAttentionImpl(), num_heads=2, head_size=8,
                                             head_size_v=8, _k_scale=1, _v_scale=1)
            modules[i] = SimpleNamespace(self_attn=attention)
        meta = SimpleNamespace(query_start_loc=Seq([0, 4]), seq_lens=Seq([18]),
                               max_query_len=4, causal=True, block_table=Table())
        query, output = Tensor(), Tensor()
        if geometry == "starts": meta.query_start_loc = Seq([0, 3, 4])
        if geometry == "length": meta.seq_lens = Seq([17])
        if geometry == "causal": meta.causal = False
        if geometry == "table": meta.block_table.shape = (2, 1)
        if geometry == "query_dtype": query.dtype = "fp16"
        if geometry == "output_rows": output.shape = (3, 2, 8)
        caches = tuple(SimpleNamespace(shape=shape, element_size=lambda: 1)
                       for shape in ((1, 2048, 1), (1, 1, 2048)))
        def context(i):
            return meta, modules[i].self_attn.attn, object(), None
        prefix = "vllm.v1.attention.ops."
        kernel = Mock()
        imports = {
            "vllm.model_executor.layers.attention.attention": SimpleNamespace(get_attention_context=context),
            prefix + "paged_attn": SimpleNamespace(PagedAttention=SimpleNamespace(split_kv_cache=lambda *args: caches)),
            prefix + "chunked_prefill_paged_decode": SimpleNamespace(chunked_prefill_paged_decode=kernel),
        }
        env = dict(contextmanager=contextmanager, ExitStack=ExitStack, ACTIVE=Mock(), fingerprints=lambda *a: [],
                   torch=SimpleNamespace(distributed=SimpleNamespace(get_world_size=lambda: tp),
                                         bfloat16="bf16", empty_like=lambda value: Tensor()))
        source = """@contextmanager
def hook(frame, indices, modules):
    handle = None
    try:
        with ExitStack() as stack:
            yield
    finally:
        ACTIVE.reset(handle)
"""
        exec(compile(stage_batched_verifier(source), "<staged-verifier-fixture>", "exec"), env)
        frame = dict(positions=list(positions), states={})
        with patch.dict(sys.modules, imports):
            try:
                with env["hook"](frame, list(indices), modules):
                    for i in hits:
                        active[i](modules[i].self_attn.attn, (query, None, None), output)
            finally:
                self.assertEqual(active, {})
                env["ACTIVE"].reset.assert_called_once()
        return frame["states"], kernel

    def test_unmarked_bypass_and_exact_layer_inventory(self):
        states, kernel = self.exercise(positions=(13,), hits=())
        self.assertEqual(states, {})
        kernel.assert_not_called()
        states, kernel = self.exercise()
        self.assertEqual(set(states["batched_paged_verifier"]), {str(i) for i in range(3, 64, 4)})
        self.assertEqual(kernel.call_count, 16)
        for call in kernel.call_args_list:
            self.assertEqual(call.kwargs["query_start_loc"], [0, 1, 2, 3, 4])
            self.assertEqual(call.kwargs["seq_lens"], [15, 16, 17, 18])

    def test_marked_descriptor_and_geometry_fail_closed(self):
        for kwargs in (dict(positions=(13, 14)), dict(indices=(1,)), dict(count=63), dict(tp=1)):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "marker or model descriptor"):
                self.exercise(**kwargs)
        for geometry in ("starts", "length", "causal", "table", "query_dtype", "output_rows"):
            with self.subTest(geometry=geometry), self.assertRaisesRegex(ValueError, "attention geometry"):
                self.exercise(geometry=geometry)
        with self.assertRaisesRegex(ValueError, "missed a full-attention layer"):
            self.exercise(hits=tuple(range(3, 60, 4)))
        with self.assertRaisesRegex(ValueError, "attention geometry"):
            self.exercise(hits=(3, 3, *range(7, 64, 4)))


class Position15GateTests(unittest.TestCase):
    def test_second_verified_row_preserves_existing_position14(self):
        from stage_qwen38_position15 import select_position15
        baseline=[(0,14)]
        self.assertEqual(select_position15("mtp",baseline,[0,1,2,3],[14,15,16,17]),[(0,14),(1,15)])
        self.assertEqual(baseline,[(0,14)])
        self.assertEqual(select_position15("control",[],[0],[15]),[(0,15)])
        for args in (("control",[],[1],[15]),("mtp",[],[0,1,2,3],[14,15,16,17]),
                     ("mtp",baseline,[0,1,2,3],[14,16,15,17])):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError,"placement"):
                select_position15(*args)

    def test_gdn_absent_biases_and_row_selection(self):
        from assess_qwen38_position15 import posview
        frame=dict(positions=[14,15], rows={"operands":[["a","b"],["w","w"],[None,None]],
                                           "gate":[None,["c","d"]]})
        self.assertEqual(posview(frame,15),{"operands":["b","w",None],"gate":[None,"d"]})
        self.assertEqual(posview(frame,14),{"operands":["a","w",None],"gate":[None,"c"]})

    def test_first_on_requires_independent_workers_and_full_repeat(self):
        from unittest.mock import patch
        import assess_qwen38_first_on as gate

        with TemporaryDirectory() as tmp:
            target, first, second = (Path(tmp) / n for n in ("target", "first", "second"))
            values = [{"gdn": {"input": "i"}, "embedding": "e", "decoder": ["d"] * 64}] * 2
            control = [dict(row, gdn={"input": "i", "convolution": "c"}) for row in values]
            def role(path, mode, **options):
                return control if mode == "control" else values

            with patch.object(gate, "verify", side_effect=role):
                with self.assertRaisesRegex(ValueError, "two fresh"):
                    gate.assess(target, first, first)
                with patch.object(gate, "read", side_effect=([1], [2])):
                    with self.assertRaisesRegex(ValueError, "full worker records"):
                        gate.assess(target, first, second)
                with patch.object(gate, "read", return_value=["same"]):
                    verdict = gate.assess(target, first, second)
                self.assertTrue(all(row["gdn_equal"]["input"] for row in verdict["ranks"]))
                self.assertTrue(all(row["target_only_observation"] == "convolution" for row in verdict["ranks"]))
            marker = first / "capture/mtp/position15-enabled"
            marker.parent.mkdir(parents=True)
            marker.touch()
            with patch.object(gate, "verify", return_value=control):
                with self.assertRaisesRegex(ValueError, "stale marker"):
                    gate.assess(target, first)


class GdnCohortAdmissionTests(unittest.TestCase):
    def test_only_bounded_ordered_gdn_sites_in_verified_config(self):
        from unittest.mock import patch
        from stage_qwen38_gdn_segment_packet import (
            FINAL_COHORT, FINAL_SCOPE, MIDDLE_COHORT, MIDDLE_SCOPE, check_extra,
        )

        kinds = [
            "full_attention" if i % 4 == 3 else "linear_attention"
            for i in range(64)
        ]
        with TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            config.write_text(json.dumps({"text_config": {"layer_types": kinds}}))
            valid = (8, 9, 10, 12, 13, 14)
            with self.assertRaisesRegex(ValueError, "unverified architecture"):
                check_extra(valid, config)
            with patch(
                "stage_qwen38_gdn_segment_packet.checksum",
                return_value="74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc",
            ):
                check_extra(valid, config)
                for invalid in (
                    (6,), (11,), (64,), (8, 8), (9, 8), (*valid, 16)
                ):
                    with self.subTest(invalid=invalid):
                        with self.assertRaisesRegex(ValueError, "ordered, distinct later GDN"):
                            check_extra(invalid, config)

                for sites, scope in (
                    (MIDDLE_COHORT, MIDDLE_SCOPE), (FINAL_COHORT, FINAL_SCOPE)
                ):
                    check_extra(sites, config, scope=scope)
                    with self.assertRaisesRegex(ValueError, "at most six"):
                        check_extra(sites, config)
                for sites, scope in (
                    (valid, MIDDLE_SCOPE),
                    ((*MIDDLE_COHORT[:-1], 32), MIDDLE_SCOPE),
                    (MIDDLE_COHORT, "other-scope"),
                    (MIDDLE_COHORT, FINAL_SCOPE),
                    (FINAL_COHORT[:-1], FINAL_SCOPE),
                ):
                    with self.subTest(sites=sites, scope=scope):
                        with self.assertRaisesRegex(ValueError, "out of named"):
                            check_extra(sites, config, scope=scope)



class GdnCommittedLogitTests(unittest.TestCase):
    def test_tentative_rows_do_not_replace_committed_logit_evidence(self):
        from assess_qwen38_all_layer_tail import compare_committed_rows

        def row(pos, logit="same"):
            return dict(
                position=pos, token=pos, hidden_sha256="hidden",
                logits_sha256=logit, top_ids=[1], top_scores=[0.0],
            )

        control = [
            {"rows": [row(14)]}, {"rows": [row(15)]}, {"rows": [row(16)]},
        ]
        verifier = [
            {"rows": [row(14), row(15, "different"), row(16, "tentative")]},
            {"rows": [row(16), row(17)]}, {"rows": [row(18)]},
        ]
        result = compare_committed_rows(control, verifier, (14, 15))
        self.assertTrue(all(result["14"].values()))
        self.assertTrue(result["15"]["hidden_sha256"])
        self.assertFalse(result["15"]["logits_sha256"])
        with self.assertRaisesRegex(ValueError, "missing observed commit boundary"):
            compare_committed_rows(control, verifier, (16,))


class PacketRolloverTests(unittest.TestCase):
    def test_successor_selects_committed_occurrence_and_actual_slot(self):
        from assess_qwen38_packet_rollover import bind

        packets = [[14, 15, 16, 17], [17, 18, 19, 20], [21, 22, 23, 24], [25]]
        events = [{"rows": [{"position": p} for p in packet]} for packet in packets]
        frames = []
        for step, (packet, indices, accepted, carry) in enumerate(zip(
            packets[:3], ([2, 3], [0, 1, 2, 3], [0]), (1, 3, 4),
            ("prefill", "write-0-2", "write-1-3"), strict=True,
        )):
            slots = [11, 7, 18, 5]
            state = dict(
                slots=slots, accepted=accepted, cu=[0, 4],
                read_slot=slots[accepted - 1], read_column=accepted - 1,
                conv_slot=slots[0],
            )
            pre = ["unused"] * 4
            pre[accepted - 1] = carry
            labels = ["same"] * len(indices)
            frames.append(dict(
                role="mtp", rank=0, packet=packet, indices=indices,
                state=dict(
                    pre=dict(state, digests=pre),
                    post=dict(state, digests=[f"write-{step}-{i}" for i in range(4)]),
                ),
                conv=dict(slot=slots[0], accepted=accepted, weight="weight",
                          current=labels, history=labels),
                embedding=labels, layers={str(i): labels for i in range(64)}, rows={},
            ))
        committed, occurrences, transitions = bind(frames, events, 0, "mtp")
        self.assertEqual(
            [(r["offset"], r["committed"]) for r in occurrences if r["pos"] == 17],
            [(3, False), (0, True)],
        )
        self.assertEqual(committed[17]["entry"], "write-0-2")
        self.assertTrue(all(r["matched_state"] for r in transitions))
        self.assertEqual(transitions[0]["actual_read_slot"], 18)
        for phase in ("pre", "post"):
            frames[1]["state"][phase]["read_slot"] = 11
        with self.assertRaisesRegex(ValueError, "native slot selection"):
            bind(frames, events, 0, "mtp")


class HoldoutAttentionSuccessorTests(unittest.TestCase):
    def test_detects_core_difference_and_rejects_changed_reference(self):
        from assess_qwen38_holdout_attention_successor import assess

        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            root, serial, verifier = (base / name for name in ("live", "serial", "verifier"))
            root.mkdir()
            (root / "exit-status.txt").write_text("0\n")
            (root / "restored-stream.json").write_text(json.dumps(
                dict(done=True, finish_events=1, content_chunks=2)))
            for mode, frozen, packet in (("control", serial, [12]), ("mtp", verifier, [12, 13, 14, 15])):
                live = root / "capture" / mode
                archived = frozen / "capture" / mode
                live.mkdir(parents=True)
                archived.mkdir(parents=True)
                for path in (root, frozen):
                    (path / f"{mode}.json").write_text(json.dumps(dict(mode=mode)))
                for rank in (0, 1):
                    frame = dict(rank=rank, step=1, positions=packet, embedding=["embedding"] * len(packet),
                                 layers={str(i): ["same" if i < 15 else mode] * len(packet)
                                         for i in range(64)})
                    for path in (live, archived):
                        (path / f"rank{rank}.jsonl").write_text(json.dumps(dict(rank=rank)))
                        (path / f"layers-rank{rank}.jsonl").write_text(json.dumps(frame))
                    stages = {site: dict(inputs=["same"], output=["same" if site == "qkv" else mode])
                              for site in ("qkv", "core", "output")}
                    stages["core"]["cache"] = dict(length=13, keys="same", values="same", scales=[1, 1])
                    (live / f"attention12-layer15-rank{rank}.jsonl").write_text(json.dumps(
                        dict(rank=rank, role=mode, packet=packet, stages=stages)))

            report = assess(root, serial, verifier, 15)
            for row in report["ranks"]:
                self.assertEqual(row["attention"]["qkv"], dict(inputs=True, output=True))
                self.assertEqual(row["attention"]["core"], dict(inputs=True, output=False))
                self.assertTrue(all(row["cache"].values()))

            for rank in (0, 1):
                path = root / "capture" / "mtp" / f"attention12-layer15-rank{rank}.jsonl"
                receipt = json.loads(path.read_text())
                receipt["stages"]["core"]["paged"] = ["control"]
                path.write_text(json.dumps(receipt))
            shadow = assess(root, serial, verifier, 15, paged_shadow=True)
            self.assertTrue(all(row["paged_shadow"]["matches_serial"] for row in shadow["ranks"]))
            self.assertFalse(any(row["paged_shadow"]["matches_verifier"] for row in shadow["ranks"]))

            receipt["stages"]["core"]["cache"]["keys"] = "changed"
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "paged shadow inputs or logical cache differ"):
                assess(root, serial, verifier, 15, paged_shadow=True)

            (root / "capture/mtp/layers-rank1.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "mtp frozen trace changed"):
                assess(root, serial, verifier, 15)
