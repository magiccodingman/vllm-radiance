"""Contract checks for the independently installed Qwen4 experimental hooks."""

import ast
import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[1] / "upstream/vllm-qwen4-engram/install-numerical-backend.py"
def load_installer(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = load_installer("numerical_installer", PATH)
certified = load_installer("certified_installer", PATH.with_name("install-certified-prefill.py"))

INDEX = """class Indexer:
    def project(self, hidden_states):
        qk = hidden_states
        return qk.split((512, 128), dim=-1)

    def project_qk(self):
        pass
"""
RUN = """class Runner:
    def run(self, input_batch, batch_desc):
        # Run model.
        output = self.model(input_batch)
        self.kv_connector.finish_forward()
        return output
"""


QSA = """def qwen4_exp_qsa_with_output(a: int) -> None:
    pass

def qwen4_exp_qsa_prepare_with_output(a: int, b: int) -> None:
    pass
"""
PLE = """def qwen4_exp_ple_short_conv(a: int):
    return a
"""


class HeldoutPleStagerTests(unittest.TestCase):
    def test_staged_ple_invokes_reference_before_observing_kv(self):
        path = PATH.parents[2] / "benchmarks/results/20261208-ie-026/stage_grouped_heldout_boundaries.py"
        stager = load_installer("heldout_ple_stager", path)
        fixture = b'''class Qwen4ExpPLELayer:
    def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
        input_ids = input_ids.reshape(-1)
        embeddings = self.ple_embedding(input_ids, query_start_loc, ngram_context)
        embeddings = self.ple_embedding.ngram_embedding.dequantize(
            embeddings, hidden_states.dtype
        )
        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
        gated_output, conv_input = key, value
        # The short-conv op consumes the gated result.
        return gated_output


def qwen4_exp_amd_ple_ngram_ids():
    pass
'''
        with patch.object(stager, "PLE_SHA", sha256(fixture).hexdigest()):
            patched = ast.parse(stager.patch_ple(fixture))
        function = patched.body[0].body[0]
        calls = [node.value for node in function.body if isinstance(node, ast.Expr)
                 and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)]
        applied, = [i for i, call in enumerate(calls) if call.func.id == "apply_heldout_ple_reference"]
        self.assertEqual(calls[applied - 1].func.id, "retain_heldout_ple_projection")
        self.assertEqual(calls[applied + 1].func.id, "observe")
        self.assertEqual(calls[applied + 1].args[1].value, "ple-kv-projection")


class InstallerTests(unittest.TestCase):
    def test_checks_all_sources_before_installing_hooks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = ((installer.INDEXER, INDEX), (installer.RUNNER, RUN),
                       (installer.QSA, QSA), (installer.PLE, PLE))
            for name, source in sources:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            pins = {name: sha256(source.encode()).hexdigest()
                    for name, source in sources}
            with patch.object(installer, "EXPECTED", {**pins, installer.RUNNER: "0" * 64}):
                with self.assertRaisesRegex(ValueError, "unsupported numerical backend source"):
                    installer.install(root)
                self.assertEqual((root / installer.INDEXER).read_text(), INDEX)
            with patch.object(installer, "EXPECTED", pins):
                installer.install(root)
                self.assertIn("return substitute(self, hidden_states, *projected)",
                              (root / installer.INDEXER).read_text())
                self.assertIn("@live_graph_boundary", (root / installer.QSA).read_text())
                self.assertIn("@live_graph_boundary", (root / installer.PLE).read_text())
                self.assertIn("with projection_scope(input_batch, batch_desc.cg_mode.name):",
                              (root / installer.RUNNER).read_text())
                with self.assertRaisesRegex(ValueError, "unsupported numerical backend source"):
                    installer.install(root)


class CertifiedInstallerTests(unittest.TestCase):
    def test_checked_hooks_reject_drift_without_partial_install(self):
        sources = {
            certified.RUNNER: """class Runner:
    def run(self, input_batch, batch_desc):
        with projection_scope(input_batch, batch_desc.cg_mode.name):
            return self.model(input_batch)
""",
            certified.QSA: """class QSA:
    def run(self, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        return qkv
""",
            certified.GDN: """class GDN:
    def run(self, hidden_states):
        if self.fused:
            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            projected_states_ba, _ = self.in_proj_ba(hidden_states)
        return projected_states_qkvz, projected_states_ba
""",
        }
        pins = {name: sha256(source.encode()).hexdigest() for name, source in sources.items()}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in sources.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            with patch.object(certified, "EXPECTED", {**pins, certified.GDN: "0" * 64}):
                with self.assertRaisesRegex(ValueError, "unsupported certified prefill source"):
                    certified.install(root)
                self.assertEqual({name: (root / name).read_text() for name in sources}, sources)
            with patch.object(certified, "EXPECTED", pins):
                certified.install(root)
                self.assertIn("certified_prefill_scope(input_batch", (root / certified.RUNNER).read_text())
                self.assertIn('certified_prefill("main_qkv"', (root / certified.QSA).read_text())
                self.assertIn('"gdn_qkvz", hidden_states', (root / certified.GDN).read_text())
                with self.assertRaisesRegex(ValueError, "unsupported certified prefill source"):
                    certified.install(root)


class CertifiedPrefillAdmissionTests(unittest.TestCase):
    def setUp(self):
        fake_backend = ModuleType("vllm.radiance_qsa_backend")
        fake_backend.live_graph_boundary = lambda function: function
        with patch.dict(sys.modules, {
            "torch": ModuleType("torch"),
            "vllm": ModuleType("vllm"),
            "vllm.radiance_qsa_backend": fake_backend,
        }):
            self.backend = load_installer(
                "certified_prefill_admission", PATH.with_name("radiance_certified_prefill.py"))
        self.load_manifest = self.backend.manifest.__wrapped__
        manifest_guard = patch.object(self.backend, "manifest", return_value={"pinned": True})
        manifest_guard.start()
        self.addCleanup(manifest_guard.stop)

    def batch(self, positions, *, peer=False, padded=None):
        return SimpleNamespace(
            req_ids=["cmpl-ie026-mhm-check-1-0"] + (["unmarked-peer"] if peer else []),
            positions=SimpleNamespace(tolist=lambda: positions),
            num_tokens=len(positions),
            num_tokens_after_padding=len(positions) if padded is None else padded,
        )

    def test_mixed_peer_and_full_graph_reject_marked_prefill(self):
        for batch, mode in ((self.batch([0, 1], peer=True), "NONE"), (self.batch([0, 1]), "FULL")):
            with self.subTest(mode=mode, ids=batch.req_ids):
                with self.assertRaisesRegex(ValueError, "exclusive eager or PIECEWISE"):
                    with self.backend.scope(batch, mode):
                        self.fail("inadmissible batch entered the certified route")

    def test_projection_probe_selects_one_site_and_rejects_unsupported_prefill(self):
        flag = "RADIANCE_CERTIFIED_PREFILL_PROBE_SITE"
        batch = self.batch([0, 1])
        for site in ("main_qkv", "gdn_qkvz"):
            with self.subTest(site=site), patch.dict("os.environ", {flag: site}):
                with self.backend.scope(batch, "NONE"):
                    self.assertEqual(self.backend.SCOPE.get()["isolated_site"], site)
                    self.backend.SCOPE.get()["sites"].update(self.backend.WIDTHS)
                self.assertIsNone(self.backend.SCOPE.get())
                with patch.dict("os.environ", {"RADIANCE_QWEN4_LIVE_GRAPH_METADATA": "1"}), self.assertRaisesRegex(ValueError, "projection isolation"):
                    with self.backend.scope(batch, "PIECEWISE"):
                        self.fail("projection probe entered graph execution")
        with patch.dict("os.environ", {flag: "unknown"}):
            with self.assertRaisesRegex(ValueError, "known site"):
                with self.backend.scope(batch, "NONE"):
                    self.fail("projection probe accepted unknown descriptor")

    @staticmethod
    def set_grouped_metadata(batch, starts, lengths, computed=(0, 0), prefilling=(True, True)):
        batch.query_start_loc = SimpleNamespace(tolist=lambda: starts)
        batch.prefill_len_np = SimpleNamespace(tolist=lambda: lengths)
        batch.num_computed_prefill_tokens_np = SimpleNamespace(tolist=lambda: list(computed))
        batch.is_prefilling_np = SimpleNamespace(tolist=lambda: list(prefilling))

    def test_explicit_stock_verifier_bypass_checks_scheduler_ownership(self):
        def vector(values):
            return SimpleNamespace(tolist=lambda: values)

        batch = self.batch([23, 24, 25, 26])
        batch.num_draft_tokens = 3
        batch.num_draft_tokens_per_req = vector([3])
        batch.query_start_loc = vector([0, 4])
        batch.is_prefilling_np = vector([False])
        flag = "RADIANCE_CERTIFIED_PREFILL_ALLOW_STOCK_SPEC_VERIFY"
        with patch.dict("os.environ", {flag: "0"}):
            with self.assertRaisesRegex(ValueError, "unexpected grouped decode"):
                with self.backend.scope(batch, "NONE"):
                    self.fail("stock verifier bypass activated by default")
        with patch.dict("os.environ", {flag: "1"}):
            with self.backend.scope(batch, "NONE"):
                self.assertIsNone(self.backend.SCOPE.get())
            for attr, invalid in (
                ("req_ids", ["cmpl-ie026-mhm-check-1-0", "peer"]),
                ("positions", vector([23, 25, 24, 26])),
                ("num_tokens_after_padding", 5),
                ("num_draft_tokens_per_req", vector([2])),
                ("num_draft_tokens", 0),
                ("query_start_loc", vector([0, 3])),
                ("is_prefilling_np", vector([True])),
            ):
                with self.subTest(attr=attr), patch.object(batch, attr, invalid):
                    with self.assertRaises(ValueError), self.backend.scope(batch, "NONE"):
                        self.fail("unsupported verifier packet entered the stock bypass")
            with self.assertRaisesRegex(ValueError, "exclusive eager"), self.backend.scope(batch, "FULL"):
                self.fail("unqualified graph verifier entered the stock bypass")

    @patch.dict("os.environ", {
        "RADIANCE_CERTIFIED_PREFILL_ALLOW_STOCK_SPEC_VERIFY": "1",
        "RADIANCE_CERTIFIED_PREFILL_GROUPED": "1",
    })
    def test_mixed_verifier_geometries_never_enter_stock_bypass(self):
        # The width-three / width-three descriptor was observed in the A11
        # dual-owner run. The asymmetric cases probe both owner orderings.
        for drafts in ((3, 3), (3, 0), (0, 3)):
            left, right = (width + 1 for width in drafts)
            for marked_slot in (0, 1):
                for graph_mode in ("NONE", "FULL"):
                    with self.subTest(drafts=drafts, marked_slot=marked_slot, graph=graph_mode):
                        batch = self.batch(list(range(23, 23 + left)) +
                                           list(range(67, 67 + right)))
                        owners = ["peer-a", "peer-b"]
                        owners[marked_slot] = batch.req_ids[0]
                        batch.req_ids = owners
                        batch.num_draft_tokens = sum(drafts)
                        batch.num_draft_tokens_per_req = SimpleNamespace(tolist=lambda: list(drafts))
                        self.set_grouped_metadata(batch, [0, left, left + right],
                                                  [left, right], computed=(23, 67),
                                                  prefilling=(False, False))
                        self.assertFalse(self.backend.stock_spec_verify(
                            batch, graph_mode, batch.positions.tolist()))
                        with self.assertRaisesRegex(ValueError, "grouped certified prefill"):
                            with self.backend.scope(batch, graph_mode):
                                self.fail("mixed verifier packet bypassed admission")

    @patch.dict("os.environ", {"RADIANCE_CERTIFIED_PREFILL_GROUPED": "1"})
    def test_grouped_prefill_requires_complete_uncomputed_scheduler_metadata(self):
        for lengths, computed, prefilling in (
            ([3, 1], (0, 0), (True, True)),
            ([2, 1], (1, 0), (True, True)),
            ([2, 1], (0, 0), (True, False)),
        ):
            with self.subTest(lengths=lengths, computed=computed, prefilling=prefilling):
                batch = self.batch([0, 1, 0], peer=True)
                self.set_grouped_metadata(batch, [0, 2, 3], lengths, computed, prefilling)
                with self.assertRaisesRegex(ValueError, "complete uncomputed prefills"):
                    with self.backend.scope(batch, "NONE"):
                        self.fail("incomplete prefill entered the certified route")

    @patch.dict("os.environ", {"RADIANCE_CERTIFIED_PREFILL_GROUPED": "1"})
    def test_grouped_prefill_resolves_only_the_marked_rows(self):
        batch = self.batch([0, 1, 0, 1, 2], peer=True)
        self.set_grouped_metadata(batch, [0, 2, 5], [2, 3])
        for expected in (slice(0, 2), slice(2, 5)):
            with self.backend.scope(batch, "NONE"):
                frame = self.backend.SCOPE.get()
                self.assertEqual(frame["focal"], expected)
                frame["sites"].update(self.backend.WIDTHS)
            self.assertIsNone(self.backend.SCOPE.get())
            batch.req_ids.reverse()

    @patch.dict("os.environ", {"RADIANCE_CERTIFIED_PREFILL_GROUPED": "1"})
    def test_grouped_prefill_rejects_cached_positions_padding_and_graphs(self):
        for positions, padded, mode, message in (
            ([1, 2, 0], 3, "NONE", "fresh contiguous"),
            ([0, 1, 0], 4, "NONE", "geometry"),
            ([0, 1, 0], 3, "PIECEWISE", "geometry"),
        ):
            with self.subTest(positions=positions, padded=padded, mode=mode):
                batch = self.batch(positions, peer=True, padded=padded)
                self.set_grouped_metadata(batch, [0, 2, 3], [2, 1])
                with self.assertRaisesRegex(ValueError, message), self.backend.scope(batch, mode):
                    self.fail("inadmissible grouped request entered the certified path")

    @patch.dict("os.environ", {
        "RADIANCE_CERTIFIED_PREFILL_CACHE_PRODUCER": "1", "RADIANCE_CERTIFIED_PREFILL_ROW_TILES": "1",
    })
    def test_cache_projection_isolation_requires_the_full_fresh_fixture(self):
        for marker, site in ((1402, "main_qkv"), (1403, "gdn_qkvz")):
            batch = self.batch(list(range(2177)))
            batch.req_ids = [f"cmpl-ie026-mhm-cert-{marker}-0"]
            self.set_grouped_metadata(batch, [0, 2177], [2177], computed=(0,), prefilling=(True,))
            with self.backend.scope(batch, "NONE"):
                frame = self.backend.SCOPE.get()
                self.assertEqual(frame["isolated_site"], site)
                frame["sites"].update(self.backend.WIDTHS)
            batch = self.batch([0, 1])
            batch.req_ids = [f"cmpl-ie026-mhm-cert-{marker}-0"]
            with self.assertRaisesRegex(ValueError, "cache projection isolation"):
                with self.backend.scope(batch, "NONE"):
                    self.fail("projection isolation admitted a different prompt geometry")

    def test_nonzero_single_row_bypasses_and_grouped_suffix_fails(self):
        with self.backend.scope(self.batch([17]), "NONE"):
            self.assertIsNone(self.backend.SCOPE.get())
        with self.assertRaisesRegex(ValueError, "unexpected grouped decode"):
            with self.backend.scope(self.batch([17, 18]), "NONE"):
                self.fail("grouped cached suffix entered the certified route")

    def test_eager_prefill_binds_both_sites_without_leaking_scope(self):
        with self.backend.scope(self.batch([0, 1]), "NONE"):
            frame = self.backend.SCOPE.get()
            self.assertEqual((frame["mode"], frame["rows"]), ("check", 2))
            frame["sites"].update(self.backend.WIDTHS)
        self.assertIsNone(self.backend.SCOPE.get())
        with self.assertRaisesRegex(ValueError, "missed a required projection"):
            with self.backend.scope(self.batch([0, 1]), "NONE"):
                self.backend.SCOPE.get()["sites"].add("main_qkv")
        self.assertIsNone(self.backend.SCOPE.get())

    def test_piecewise_prefill_requires_live_metadata_and_exact_positions(self):
        flag = "RADIANCE_QWEN4_LIVE_GRAPH_METADATA"
        with patch.dict("os.environ", {flag: "0"}):
            with self.assertRaisesRegex(ValueError, "held-out prefill geometry rejected"):
                with self.backend.scope(self.batch([0, 1]), "PIECEWISE"):
                    self.fail("PIECEWISE prefill entered without live graph metadata")
        with patch.dict("os.environ", {flag: "1"}):
            with self.backend.scope(self.batch([0, 1]), "PIECEWISE"):
                frame = self.backend.SCOPE.get()
                self.assertEqual(frame["graph_mode"], "PIECEWISE")
                frame["sites"].update(self.backend.WIDTHS)
            for batch in (self.batch([0, 2]), self.batch([0, 1], padded=3)):
                with self.subTest(batch=batch):
                    with self.assertRaisesRegex(ValueError, "held-out prefill geometry rejected"):
                        with self.backend.scope(batch, "PIECEWISE"):
                            self.fail("PIECEWISE prefill entered with unsupported positions")
        self.assertIsNone(self.backend.SCOPE.get())

    def test_full_decode_opt_in_bypasses_only_one_unpadded_nonzero_row(self):
        flag = {"RADIANCE_CERTIFIED_PREFILL_ALLOW_FULL_DECODE": "1"}
        with patch.dict("os.environ", {"RADIANCE_CERTIFIED_PREFILL_ALLOW_FULL_DECODE": "0"}):
            with self.assertRaisesRegex(ValueError, "exclusive eager or PIECEWISE"):
                with self.backend.scope(self.batch([17]), "FULL"):
                    self.fail("FULL decode silently entered without opt-in")
        with patch.dict("os.environ", flag):
            with self.backend.scope(self.batch([17]), "FULL"):
                self.assertIsNone(self.backend.SCOPE.get())
            invalid = (self.batch([0]), self.batch([16, 17]), self.batch([17], padded=2),
                       self.batch([17], peer=True))
            for batch in invalid:
                with self.subTest(batch=batch):
                    with self.assertRaisesRegex(ValueError, "exclusive eager or PIECEWISE"):
                        with self.backend.scope(batch, "FULL"):
                            self.fail("FULL graph entered with an unsupported geometry")

    def test_width_three_verification_cannot_use_single_row_bypass(self):
        flags = {
            "RADIANCE_CERTIFIED_PREFILL_ALLOW_FULL_DECODE": "1",
            "RADIANCE_QWEN4_LIVE_GRAPH_METADATA": "1",
        }
        with patch.dict("os.environ", flags):
            for mode in ("NONE", "PIECEWISE", "FULL"):
                with self.subTest(mode=mode):
                    with self.assertRaises(ValueError):
                        with self.backend.scope(self.batch([17, 18, 19, 20]), mode):
                            self.fail("Marked width-three verifier entered the certified route")
                    self.assertIsNone(self.backend.SCOPE.get())

    def test_tp1_manifest_requires_its_explicit_opt_in(self):
        sites = dict.fromkeys(self.backend.WIDTHS, "a" * 64)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weights.json"

            def load(data, flag):
                payload = json.dumps(data).encode()
                path.write_bytes(payload)
                with patch.dict("os.environ", {
                    "RADIANCE_CERTIFIED_PREFILL_MANIFEST": str(path),
                    "RADIANCE_CERTIFIED_PREFILL_SHA256": sha256(payload).hexdigest(),
                    "RADIANCE_CERTIFIED_PREFILL_TP1_TILED": flag,
                }):
                    return self.load_manifest()

            self.assertEqual(load({"0": sites}, "1"), {"0": sites})
            self.assertEqual(load({"0": sites, "1": sites}, "0"), {"0": sites, "1": sites})
            with self.assertRaisesRegex(ValueError, "pinned projection weights"):
                load({"0": sites}, "0")
            with self.assertRaisesRegex(ValueError, "pinned projection weights"):
                load({"0": sites, "1": sites}, "1")


class CertifiedRowTilingTests(unittest.TestCase):
    def test_tail_and_workspace_bound_preserve_focal_row_order(self):
        import os

        import numpy as np

        class Buffer:
            def __init__(self, values):
                self.values = values

            def __len__(self):
                return len(self.values)

            def __getitem__(self, rows):
                return Buffer(self.values[rows])

            def copy_(self, other):
                self.values[:] = other.values

            def numel(self):
                return self.values.size

            def element_size(self):
                return self.values.itemsize

        row_counts = []

        def tile(inputs, weight):
            row_counts.append(len(inputs))
            result = Buffer(inputs.values @ weight.values.T)
            return result, float(len(inputs)), len(inputs) * 20

        path = PATH.with_name("radiance_certified_prefill.py")
        function, = (node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name == "prepared_rows")
        scope = dict(os=os, prepared_tile=tile, torch=SimpleNamespace(
            empty_like=lambda output: Buffer(np.empty_like(output.values))))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
        inputs = Buffer(np.arange(770).reshape(385, 2))
        weights = Buffer(np.arange(6).reshape(3, 2))
        output = Buffer(np.empty((385, 3), dtype=np.int64))
        flag = "RADIANCE_CERTIFIED_PREFILL_ROW_TILES"
        with patch.dict(os.environ, {flag: "0"}):
            baseline, _, _ = scope["prepared_rows"](inputs, weights, output)
        self.assertEqual(row_counts, [385])
        row_counts.clear()
        with patch.dict(os.environ, {flag: "1"}):
            actual, elapsed, peak = scope["prepared_rows"](inputs, weights, output)
        self.assertEqual(row_counts, [128, 128, 128, 1])
        np.testing.assert_array_equal(actual.values, baseline.values)
        self.assertEqual(elapsed, 385)
        self.assertEqual(peak, 128 * 20 + actual.values.nbytes)


class CertifiedCacheEvidenceTests(unittest.TestCase):
    def test_wire_evidence_rejects_unstable_stock_and_forged_field_parity(self):
        path = PATH.parents[2] / "benchmarks/results/20261208-ie-026/assess_qwen4_cache_projection_isolation.py"
        gate = load_installer("cache_projection_evidence", path)
        values = ["a", "b", "b", "c", "d", "d"]
        wire = {key: value * 64 for key, value in zip(gate.STOCK + gate.CANDIDATE, values, strict=True)}

        def receipt():
            comparisons = {f"{a}__{b}": {"exact": {
                field: field != "logprobs" or wire[a] == wire[b] for field in gate.WIRE
            }} for a, b in gate.PAIRS}
            return {"wire_sha256": wire, "comparisons": comparisons}

        self.assertEqual(gate.validate_wires(receipt()), wire)
        changed = receipt()
        changed["comparisons"]["certified_resume__stock_resume"]["exact"]["logprobs"] = True
        with self.assertRaisesRegex(ValueError, "disagrees with its digest"):
            gate.validate_wires(changed)
        wire["stock_repeat"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "stock cache consumer was not repeatable"):
            gate.validate_wires(receipt())


class CertifiedCacheProducerTests(unittest.TestCase):
    def test_only_complete_eager_prefill_at_the_measured_block_is_admitted(self):
        import os

        path = PATH.with_name("radiance_certified_prefill.py")
        function, = (node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name == "cache_producer_prefill")
        scope = dict(os=os)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)

        def metadata(values):
            return SimpleNamespace(tolist=lambda: values)

        batch = SimpleNamespace(
            num_tokens=2177,
            query_start_loc=metadata([0, 2177]),
            num_computed_prefill_tokens_np=metadata([0]),
            prefill_len_np=metadata([2177]),
            is_prefilling_np=metadata([True]),
        )
        gate = scope["cache_producer_prefill"]
        flags = {"RADIANCE_CERTIFIED_PREFILL_CACHE_PRODUCER": "1",
                 "RADIANCE_CERTIFIED_PREFILL_ROW_TILES": "1"}
        with patch.dict(os.environ, flags):
            self.assertTrue(gate(batch, "NONE"))
            self.assertFalse(gate(batch, "PIECEWISE"))
            for field, value in (
                ("num_tokens", 2178),
                ("query_start_loc", metadata([0, 1088, 2177])),
                ("num_computed_prefill_tokens_np", metadata([1])),
                ("prefill_len_np", metadata([4352])),
                ("is_prefilling_np", metadata([False])),
            ):
                with self.subTest(field=field), patch.object(batch, field, value):
                    self.assertFalse(gate(batch, "NONE"))
            with patch.dict(os.environ, {"RADIANCE_CERTIFIED_PREFILL_ROW_TILES": "0"}):
                self.assertFalse(gate(batch, "NONE"))
