"""CPU checks for the opt-in resident observer transition."""

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from assess_verifier_emissions import compare_next_decoder, compare_successor_wire, match_wire_emission


SOURCE = Path(__file__).with_name("radiance_grouped_observer.py")


def worker():
    spec = importlib.util.spec_from_file_location("resident_observer_fixture", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WireEmissionTest(unittest.TestCase):
    def test_matching_tokens_outside_accepted_prefix_are_not_the_emission(self):
        rows = [dict(query_position=52, token_id="old"),
                dict(query_position=53, token_id="same"),
                dict(query_position=54, token_id="same"),
                dict(query_position=55, token_id="same"),
                dict(query_position=57, token_id="last")]
        self.assertEqual(match_wire_emission(rows, [53, 54, 55, 56], ["same", "same"]), [[53, 54]])
        self.assertEqual(match_wire_emission(rows, [53, 54, 55, 56], ["same", "same", "last"]), [])
        self.assertEqual(match_wire_emission(rows, [54, 55, 56, 57], ["same", "last"]), [])

    def test_evaluated_but_rejected_tail_needs_a_new_producer(self):
        rows = [dict(query_position=position, token_id=token)
                for position, token in zip(range(53, 58), ("a", "b", "c", "c", "d"), strict=True)]
        self.assertEqual(match_wire_emission(rows, [53, 54, 55, 56], ["a", "b", "c"]), [[53, 54, 55]])
        self.assertEqual(match_wire_emission(rows, [56, 57], ["c", "d"]), [[56, 57]])
        self.assertEqual(match_wire_emission(rows, [53, 54, 55, 56], ["c", "d"]), [])

    def test_empty_or_duplicated_emission_is_rejected(self):
        row = dict(query_position=53, token_id="same")
        with self.assertRaisesRegex(ValueError, "outside verifier query"):
            match_wire_emission([row], [53], [])
        with self.assertRaisesRegex(ValueError, "more than once"):
            match_wire_emission([row, row], [53], ["same"])


class NextWireEvidenceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.solo = self.fixture("solo", mixed=False, next_wire=True)
        self.mixed = self.fixture("mixed", mixed=True, next_wire=True)
        self.prior_solo = self.fixture("prior-solo", mixed=False, next_wire=False)
        self.prior_mixed = self.fixture("prior-mixed", mixed=True, next_wire=False)

    def fixture(self, name, *, mixed, next_wire):
        panel = self.root / name / "panel-3"
        observer = panel / "observer"
        observer.mkdir(parents=True)
        rows = [dict(query_position=pos, token_id=f"token-{pos}", token_logprobs="score", top_logprobs="top")
                for pos in range(48, 61)]
        wire = {wave: {"transaction-retry": rows} for wave in ("solo_before", "solo_after", "paired_reversed")}
        if mixed:
            paired = [dict(row) for row in rows]
            paired[8]["token_id"] = "mixed-56"
            wire["paired_first"] = {"transaction-retry": paired}
        for wave in ("on", "off-before", "off-after"):
            (panel / f"{wave}-positions.json").write_text(json.dumps(wire))
            (panel / f"{wave}.json").write_text("{}")
        specs = [(49, 49, 3, False, None), (53, 52, 1, False, None)]
        if mixed:
            specs += [(49, 49, 3, True, None), (53, 52, 1, True, None)]
        specs.append((57, 53, 3, mixed, "successor_slot"))
        if next_wire:
            # The focal owner moves to slot zero in the mixed continuation.
            specs.append((60, 56, 1, False, "next_wire_slot"))
        for rank in (0, 1):
            for step, (host, start, count, paired, kind) in enumerate(specs):
                slot = int(paired)
                owners = ["peer", "focal"] if paired else ["focal"]
                positions = list(range(start, start + 4))
                packet = dict(owners=owners, query_starts=[0, 4, 8] if paired else [0, 4],
                              positions=[20, 21, 22, 23] + positions if paired else positions,
                              computed_tokens_host=[23, host] if paired else [host],
                              proposed_drafts=[3, 3] if paired else [3], input_hmac=["input"] * len(owners),
                              seed_hmac=["seed"] * len(owners), proposal_hmac=["draft"] * len(owners))
                if kind:
                    packet[kind] = slot
                emitted = [f"token-{position}" for position in positions[:count]]
                if mixed and kind == "next_wire_slot":
                    emitted[0] = "mixed-56"
                verifier = dict(rank=rank, step=step, slot=slot, owner="focal", query_positions=positions,
                                emitted_token_sha256=emitted, sampled_count=count, rejected_count=4 - count,
                                hashes=dict(hidden="hidden", target_logits="logits"))
                if kind == "next_wire_slot":
                    verifier["first_query_hashes"] = {"hidden": "a" * 64, "target_logits": ("b" if mixed else "c") * 64}
                (observer / f"packet-rank-{rank}-step-{step:03}.json").write_text(json.dumps(packet))
                (observer / f"target-verifier-rank-{rank}-step-{step:03}.json").write_text(json.dumps(verifier))
        return panel

    def compare(self):
        return compare_successor_wire(self.solo, self.mixed, next_wire=True,
                                      original_solo=self.prior_solo, original_mixed=self.prior_mixed)

    def test_joins_next_emission_after_slot_change_and_compares_first_query(self):
        report = self.compare()
        self.assertEqual(report["exact_prefix"], list(range(48, 56)))
        self.assertEqual(report["first_divergent_wire"]["position"], 56)
        self.assertEqual(report["first_divergent_wire"]["producers"]["mixed"]["step"], 5)
        self.assertTrue(report["next_packet_matches"]["seed_hmac"])
        self.assertEqual(report["next_first_query_matches"], {"hidden": True, "target_logits": False})

    def test_decoder_census_requires_frozen_raw_scores_on_both_ranks(self):
        receipt = self.root / "paired-receipt.json"
        receipt.write_text(json.dumps(self.compare()))
        for panel, step in ((self.solo, 3), (self.mixed, 5)):
            for rank in (0, 1):
                layers = {str(layer): dict(residual="r", block="b", injection="i") for layer in range(40)}
                if panel == self.mixed:
                    layers["4"]["block"] = "different"
                path = panel / "observer" / f"next-wire-decoder-rank-{rank}.json"
                path.write_text(json.dumps(dict(rank=rank, step=step, layers=layers)))
        args = self.solo, self.mixed, self.prior_solo, self.prior_mixed, receipt
        report = compare_next_decoder(*args)
        self.assertEqual([report["ranks"][r]["first_unequal_exit"] for r in (0, 1)], [4, 4])
        path = self.mixed / "observer/target-verifier-rank-0-step-005.json"
        frame = json.loads(path.read_text())
        frame["hashes"]["target_logits"] = "changed"
        path.write_text(json.dumps(frame))
        with self.assertRaisesRegex(ValueError, "TP ranks disagree"):
            compare_next_decoder(*args)

    def test_changed_seed_and_missing_first_query_are_rejected(self):
        path = self.mixed / "observer/packet-rank-0-step-005.json"
        packet = json.loads(path.read_text())
        path.write_text(json.dumps(dict(packet, seed_hmac=["stale"])))
        with self.assertRaisesRegex(ValueError, "TP ranks disagree on the position-56 packet"):
            self.compare()
        path.write_text(json.dumps(packet))
        path = self.mixed / "observer/target-verifier-rank-0-step-005.json"
        frame = json.loads(path.read_text())
        del frame["first_query_hashes"]
        path.write_text(json.dumps(frame))
        with self.assertRaisesRegex(ValueError, "lacks first query fingerprints"):
            self.compare()


class ResidentPanelTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.env = patch.dict(os.environ, {
            "RADIANCE_GROUPED_OBSERVER_DIR": str(self.root),
            "RADIANCE_GROUPED_OBSERVER_RESIDENT": "1",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.workers = [worker(), worker()]

    def publish(self, number):
        directory = self.root / f"panel-{number}"
        directory.mkdir()
        request = self.root / "resident-next"
        request.write_text(str(number))
        request.replace(self.root / "resident-panel")
        return directory

    def test_diagnostic_prefix_keeps_history_and_rejects_wrong_witness(self):
        module = self.workers[0]
        witness = dict(step=7, query_starts=[0, 4, 8],
                       computed_tokens_host=[62, 53], proposal_hmac=["peer", "focal"])
        check = module._retain_packet_in_diagnostic_prefix
        self.assertTrue(check(self.root, dict(witness, step=22)))
        (self.root / "packet-diagnostic-prefix").write_text(json.dumps(witness))
        self.assertTrue(check(self.root, {"step": 6}))
        self.assertTrue(check(self.root, witness))
        self.assertFalse(check(self.root, dict(witness, step=22)))
        for key, value in (
            ("query_starts", [0, 8]), ("computed_tokens_host", [53, 62]),
            ("proposal_hmac", ["focal", "peer"]),
        ):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "wrong focal packet"):
                check(self.root, dict(witness, **{key: value}))

    def test_successor_owner_can_change_slots_with_host_count_lag(self):
        previous = dict(owners=["peer", "focal"], computed_tokens_host=[62, 53])
        following = dict(owners=["focal", "other"], computed_tokens_host=[54, 72],
                         proposed_drafts=[3, 3])
        select = self.workers[0]._successor_slot
        self.assertEqual(select(previous, following), 0)
        self.assertIsNone(select(previous, dict(following, owners=["peer", "other"])))
        self.assertEqual(select(previous, dict(following, computed_tokens_host=[56, 72])), 0)

    def test_successor_exit_scope_is_opt_in_and_leaves_corrections_inactive(self):
        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        module._SUCCESSOR_PACKET = {"successor_slot": 1}
        self.assertFalse(module.captures_decoder_exit(0))
        (directory / "target-layer-enabled").touch()
        (directory / "target-verifier-successor-exits").touch()
        self.assertTrue(module.captures_decoder_exit(0))
        self.assertTrue(module.captures_decoder_exit(3))
        self.assertFalse(module.captures_decoder_exit(4))
        with patch.object(module, "_snapshot_target_layer") as snapshot:
            module.observe_target_layer("gdn1.qkv", None)
            snapshot.assert_not_called()
            module.observe_target_layer("exit.00.block", None)
            snapshot.assert_called_once_with("exit.00.block", None, module._SUCCESSOR_PACKET, 1,
                                             owner_override=None, prepared_norm=False)
        self.assertIsNone(module._ACTIVE_PACKET)

    def test_successor_attention_trace_requires_its_own_marker(self):
        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        module._SUCCESSOR_PACKET = {"successor_slot": 0}
        (directory / "target-layer-enabled").touch()
        name = "successor.layer0.attention_input"
        with patch.object(module, "_snapshot_target_layer") as snapshot:
            module.observe_target_layer(name, None)
            snapshot.assert_not_called()
            (directory / "target-verifier-successor-attention").touch()
            module.observe_target_layer(name, None)
            snapshot.assert_called_once_with(name, None, module._SUCCESSOR_PACKET, 0,
                                             owner_override=None, prepared_norm=False)

    def test_successor_carry_tap_skips_predecessor_even_when_enabled(self):
        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        for name in ("target-layer-enabled", "target-verifier-successor-layer3"):
            (directory / name).touch()
        module._ACTIVE_PACKET = {}
        site = "successor.layer3.carried_block"
        with patch.object(module, "_snapshot_target_layer") as snapshot:
            module.observe_target_layer(site, None)
            snapshot.assert_not_called()
            module._ACTIVE_PACKET = None
            module._SUCCESSOR_PACKET = {"successor_slot": 1}
            module.observe_target_layer(site, None)
            snapshot.assert_called_once_with(site, None, module._SUCCESSOR_PACKET, 1,
                                             owner_override=None, prepared_norm=False)

    def test_successor_exit_sweep_keeps_the_model_layer_bound(self):
        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        (directory / "target-verifier-successor-exits").touch()
        module._SUCCESSOR_PACKET = {"successor_slot": 0}
        self.assertFalse(module.captures_decoder_exit(4))
        (directory / "target-verifier-successor-exit-sweep").touch()
        self.assertTrue(module.captures_decoder_exit(4))
        self.assertTrue(module.captures_decoder_exit(39))
        self.assertFalse(module.captures_decoder_exit(40))

    def test_successor_qsa_seven_trace_keeps_only_layer_seven_and_declared_exits(self):
        module = self.workers[0]
        directory = self.publish(1)
        module._activate_resident_panel("NONE", 0)
        (directory / "target-layer-enabled").touch()
        (directory / "target-verifier-successor-exits").touch()
        (directory / "target-verifier-successor-layer7").touch()
        (directory / "target-verifier-successor-exit-sweep").write_text("8\n")
        module._SUCCESSOR_PACKET = {"successor_slot": 1}

        with patch.object(module, "_snapshot_target_layer") as snapshot:
            for site in ("gdn5.qkv", "qsa11.raw-qkv", "exit.08.block"):
                module.observe_target_layer(site, None)
            snapshot.assert_not_called()
            for site in ("qsa7.raw-qkv", "successor.layer7.carried_block", "exit.07.block"):
                module.observe_target_layer(site, None)
            self.assertEqual([call.args[0] for call in snapshot.call_args_list],
                             ["qsa7.raw-qkv", "successor.layer7.carried_block", "exit.07.block"])

    def test_successor_qkv_certificates_isolate_layer_and_reject_stale_payload(self):
        root = self.publish(1)
        newer = root / "successor-qsa7-payloads"
        newer.mkdir()
        name = "qkv-rank-0-position-54.raw"
        old_payload, new_payload = b"\x03" * 9216, b"\x07" * 9216
        (root / name).write_bytes(old_payload)
        (newer / name).write_bytes(new_payload)
        read = self.workers[0]._read_successor_projection_payload
        old_hash = hashlib.sha256(old_payload).hexdigest()
        new_hash = hashlib.sha256(new_payload).hexdigest()

        self.assertEqual(read(root, "qsa3", "qkv", 0, 54, old_hash), old_payload)
        self.assertEqual(read(root, "qsa7", "qkv", 0, 54, new_hash), new_payload)
        gdn = root / "successor-gdn9-payloads"
        gdn.mkdir()
        gdn_row = b"\x09" * 12288
        (gdn / "qkvz-rank-0-position-54.raw").write_bytes(gdn_row)
        self.assertEqual(read(root, "gdn9", "qkvz", 0, 54, hashlib.sha256(gdn_row).hexdigest()), gdn_row)
        out_row = b"\x17" * 4096
        (gdn / "out-rank-0-position-54.raw").write_bytes(out_row)
        self.assertEqual(read(root, "gdn9", "out", 0, 54, hashlib.sha256(out_row).hexdigest()), out_row)
        with self.assertRaisesRegex(ValueError, "gdn9 OUT row payload failed authentication"):
            read(root, "gdn9", "out", 0, 54, hashlib.sha256(gdn_row).hexdigest())


        (newer / name).write_bytes(old_payload)
        with self.assertRaisesRegex(ValueError, "qsa7 QKV row payload failed authentication"):
            read(root, "qsa7", "qkv", 0, 54, new_hash)
        self.assertEqual(read(root, "qsa3", "qkv", 0, 54, old_hash), old_payload)

    def test_successor_block_nine_taps_skip_predecessor_capture_budget(self):
        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        (directory / "target-layer-enabled").touch()
        (directory / "target-verifier-successor-layer9").touch()
        module._ACTIVE_PACKET = {}
        sites = ("layer9.attention_input", "gdn9.qkv", "successor.layer9.moe.routed")

        with patch.object(module, "_snapshot_target_layer") as snapshot:
            for site in sites:
                module.observe_target_layer(site, None)
            snapshot.assert_not_called()
            module._ACTIVE_PACKET = None
            module._SUCCESSOR_PACKET = {"successor_slot": 0}
            for site in sites:
                module.observe_target_layer(site, None)
            self.assertEqual(tuple(call.args[0] for call in snapshot.call_args_list), sites)

    def test_successor_gdn_entry_routes_to_layer_zero_only(self):
        from types import SimpleNamespace

        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        for name in ("gdn-entry-enabled", "target-verifier-successor-gdn-entry",
                     "target-gdn30-entry"):
            (directory / name).touch()
        module._SUCCESSOR_PACKET = {
            "owners": ["peer", "focal"], "successor_slot": 1,
            "computed_tokens_host": [56, 56],
        }
        metadata = SimpleNamespace(num_prefills=0, num_decodes=0, num_spec_decodes=2)
        layer = SimpleNamespace(prefix="model.layers.30.linear_attn", gdn_decode_kernel="triton")
        module.observe_gdn_entry(layer, metadata, None, None)
        self.assertFalse(module._STATE_ENTRIES)
        layer.prefix = "model.layers.0.linear_attn"
        with self.assertRaisesRegex(ValueError, "was not prepared"):
            module.observe_gdn_entry(layer, metadata, None, None)

    def test_two_workers_rotate_and_clear_all_panel_state(self):
        first = self.publish(1)
        for rank, module in enumerate(self.workers):
            module._activate_resident_panel("NONE", rank)
            self.assertEqual(Path(module._observer_directory()), first)
            self.assertFalse(module.captures_decoder_exit(30))
            for name in module._PANEL_STATE:
                setattr(module, name, object())
            module._PACKET_DRAINED = True
            module._PACKET_RECORDS = [{"sentinel": rank}]
        second = self.publish(2)
        (second / "target-resident-exits-28-30").touch()
        (second / "target-resident-layer29-boundary").touch()
        initial = worker()
        for rank, module in enumerate(self.workers):
            module._activate_resident_panel("NONE", rank)
            module._activate_resident_panel("NONE", rank)
            self.assertEqual(Path(module._observer_directory()), second)
            self.assertTrue(module.captures_layer29_boundary())
            self.assertTrue(module.captures_decoder_exit(29))
            self.assertFalse(module.captures_decoder_exit(30))
            self.assertFalse(module.captures_decoder_exit(26))
            for name in module._PANEL_STATE:
                self.assertEqual(getattr(module, name), getattr(initial, name))
            self.assertEqual(json.loads((second / f"resident-rank-{rank}.json").read_text()),
                             {"panel": 2, "rank": rank, "graph_mode": "NONE"})

    def test_layer5_taps_do_not_charge_an_unmarked_panel(self):
        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        (directory / "target-layer-enabled").touch()
        module._ACTIVE_PACKET = {"computed_tokens_host": [49], "graph_mode": "FULL"}
        for site in ("gdn5.qkv", "gdn5.out_local", "layer5.attention_input"):
            module.observe_target_layer(site, None)
        self.assertEqual(module._TARGET_LAYER_BYTES, 0)
        self.assertFalse(module._TARGET_LAYER_FRAMES)

    def test_layer5_early_tail_has_bounded_decoder_exits(self):
        directory = self.publish(1)
        module = self.workers[0]
        module._activate_resident_panel("NONE", 0)
        for name in ("target-decoder-followup", "target-decoder-followup-early",
                     "target-gdn5-followup", "target-gdn5-early-tail"):
            (directory / name).touch()
        self.assertTrue(module.captures_decoder_exit(5))
        self.assertTrue(module.captures_decoder_exit(12))
        self.assertFalse(module.captures_decoder_exit(13))

    def test_four_panels_are_allowed_but_fifth_is_rejected(self):
        module = self.workers[0]
        for number in range(1, 5):
            directory = self.publish(number)
            module._activate_resident_panel("NONE", 0)
            self.assertEqual(Path(module._observer_directory()), directory)
            module._PACKET_DRAINED = True
            module._PACKET_RECORDS = [{"sentinel": number}]
        self.publish(5)
        with self.assertRaisesRegex(ValueError, "invalid resident panel"):
            module._activate_resident_panel("NONE", 0)

    def test_explicit_sixteen_panel_limit(self):
        module = self.workers[0]
        with patch.dict(os.environ, {"RADIANCE_GROUPED_OBSERVER_PANEL_LIMIT": "16"}):
            for number in range(1, 17):
                directory = self.publish(number)
                module._activate_resident_panel("NONE", 0)
                self.assertEqual(Path(module._observer_directory()), directory)
                module._PACKET_DRAINED = True
                module._PACKET_RECORDS = [{"sentinel": number}]
            self.publish(17)
            with self.assertRaisesRegex(ValueError, "invalid resident panel"):
                module._activate_resident_panel("NONE", 0)

    def test_refuses_graph_stale_evidence_and_undrained_transition(self):
        first = self.publish(1)
        module = self.workers[0]
        with self.assertRaisesRegex(ValueError, "ordered eager"):
            module._activate_resident_panel("FULL", 0)
        stale = first / "packet-rank-0-step-000.json"
        stale.touch()
        with self.assertRaisesRegex(ValueError, "stale evidence"):
            module._activate_resident_panel("NONE", 0)
        stale.unlink()
        module._activate_resident_panel("NONE", 0)
        self.publish(2)
        with self.assertRaisesRegex(ValueError, "did not drain"):
            module._activate_resident_panel("NONE", 0)

    def test_stock_replay_requires_an_exclusive_layer30_panel(self):
        directory = self.publish(1)
        required = {
            "target-resident-layer29-boundary",
            "target-resident-exit30-after-gdn29",
            "target-gdn29-qkvz-replay",
            "target-resident-layer30-boundary",
            "target-gdn30-projection-only",
            "target-gdn30-qkvz-replay",
        }
        for name in required:
            (directory / name).touch()
        self.workers[0]._activate_resident_panel("NONE", 0)
        self.assertTrue(self.workers[0].captures_layer30_boundary())
        (directory / "target-gdn30-direct-linear").touch()
        with self.assertRaisesRegex(ValueError, "exclusive matched QKV panel"):
            self.workers[1]._activate_resident_panel("NONE", 1)
        self.assertFalse((directory / "resident-rank-1.json").exists())

    def test_focal_norm_budget_requires_preallocated_layer30_stock_replay(self):
        directory = self.publish(1)
        for name in (
            "target-resident-layer29-boundary", "target-resident-exit30-after-gdn29",
            "target-gdn29-qkvz-replay", "target-resident-layer30-boundary",
            "target-gdn30-projection-only", "target-gdn30-qkvz-replay",
            "target-gdn30-norm-frontier", "target-gdn30-norm-budget-focal",
            "target-layer-enabled",
        ):
            (directory / name).touch()
        with self.assertRaisesRegex(ValueError, "focal GDN norm budget"):
            self.workers[0]._activate_resident_panel("NONE", 0)
        (directory / "target-gdn30-norm-preallocated").touch()
        module = self.workers[1]
        module._activate_resident_panel("NONE", 1)
        module._ACTIVE_PACKET = {}
        # An excluded site returns before reading packet metadata or the tensor.
        for site in ("layer30.mlp_input", "exit.30.residual", "exit.30.block", "exit.30.injection"):
            module.observe_target_layer(site, None)
        self.assertEqual(module._TARGET_LAYER_BYTES, 0)
        with self.assertRaises(KeyError):
            module.observe_target_layer("layer30.attention_result", None)

    def test_module_global_writes_are_accounted_for(self):
        module = self.workers[0]
        declared = {name for node in ast.walk(ast.parse(SOURCE.read_text()))
                    if isinstance(node, ast.Global) for name in node.names}
        self.assertLessEqual(declared, set(module._PANEL_STATE)
                             | {"_RESIDENT_PANEL", "_RESIDENT_DIRECTORY", "_RESIDENT_LATE_EXITS", "_RESIDENT_LAYER29", "_RESIDENT_EXIT30"})


if __name__ == "__main__":
    unittest.main()
