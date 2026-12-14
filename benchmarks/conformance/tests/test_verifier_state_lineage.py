from dataclasses import replace
import unittest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.state_producer_trace import compare_cache_hit_state
from qwen_r9700_lab.verifier_row_ownership import query_spans
from qwen_r9700_lab.verifier_state_lineage import (
    GDNVerifierEntry,
    StateLifetime,
    StateObservation,
    StateVersion,
    gdn_verifier_entry,
    require_state_lineage,
)


class VerifierStateLineageTest(unittest.TestCase):
    def setUp(self):
        lifetime = StateLifetime("image", "checkpoint", 0, 2, 7, 11)
        self.state = StateVersion(lifetime, "recurrent", "prefix", 1024, 2, "stock")
        self.spans = query_spans(["peer", "focal"], [0, 1, 5], [1, 4], 5)

    def check(self, producer, consumer=None, owner="focal"):
        return require_state_lineage(
            self.spans, owner, 1, producer, consumer or self.state, self.state
        )

    def test_exact_lineage(self):
        self.assertEqual(self.check(self.state), self.state)

    def test_stale_reused_block_and_wrong_rank(self):
        for changed in (dict(generation=10), dict(rank=1), dict(cache_group=3)):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "versions differ"):
                self.check(replace(self.state, lifetime=replace(self.state.lifetime, **changed)))

    def test_agreeing_producer_and_consumer_cannot_override_expected_contract(self):
        for changed in (dict(arithmetic="canonical"), dict(history="other"),
                        dict(position=1023), dict(accepted_offset=0), dict(kind="convolution")):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "expected state"):
                wrong = replace(self.state, **changed)
                self.check(wrong, wrong)

    def test_wrong_row_owner(self):
        with self.assertRaisesRegex(ValueError, "owned logit row"):
            self.check(self.state, owner="peer")


class MatchedCacheHitStateTest(unittest.TestCase):
    def test_separates_content_from_allocator_identity(self):
        key = (1, 0, "kv")
        stock_version = StateVersion(StateLifetime("image", "checkpoint", 1, 0, 5, 2),
                                     "kv", "prefix", 2175, 0, "stock")
        cert_version = replace(stock_version, lifetime=replace(stock_version.lifetime, block=6),
                               arithmetic="certified")

        def observed(version, word):
            return StateObservation(0, version, {"kv": {"shape": [4], "dtype": "fp8", "sha256": word * 64}})

        stock = observed(stock_version, "a")
        cert = observed(cert_version, "b")

        def compare(write, read, expected=cert_version):
            return compare_cache_hit_state({key: (stock, stock, stock_version)},
                                           {key: (write, read, expected)}, required={key})

        self.assertFalse(compare(cert, cert)[key]["kv"]["equal"])
        with self.assertRaisesRegex(DiagnosticError, "write and read"):
            compare(cert, observed(cert_version, "c"))
        stale = replace(cert_version, lifetime=replace(cert_version.lifetime, generation=1))
        with self.assertRaisesRegex(DiagnosticError, "lifetime"):
            compare(cert, observed(stale, "b"))
        wrong_position = replace(cert_version, position=2174)
        with self.assertRaisesRegex(DiagnosticError, "prefix identities"):
            observation = observed(wrong_position, "b")
            compare(observation, observation, wrong_position)

        with self.assertRaisesRegex(DiagnosticError, "layer"):
            compare(cert, replace(cert, layer=1))


class GDNVerifierEntryTest(unittest.TestCase):
    def test_convolution_window_and_recurrent_slot_are_distinct(self):
        indices = [7, 13, 16, 20]
        for accepted, slot in enumerate(indices, 1):
            with self.subTest(accepted=accepted):
                self.assertEqual(gdn_verifier_entry(
                    indices, accepted, slots=32, kernel_width=4, history_tokens=6,
                ), GDNVerifierEntry(7, accepted - 1, accepted + 2, slot))

    def test_rejects_unusable_live_metadata(self):
        for indices, accepted, size in (([0, 13], 2, 6), ([7, 0], 2, 6),
                                        ([7, 32], 2, 6), ([7, 13], 0, 6),
                                        ([7, 13], 3, 6), ([7, 13], 2, 3)):
            with self.subTest(indices=indices, accepted=accepted, size=size):
                with self.assertRaises(ValueError):
                    gdn_verifier_entry(indices, accepted, slots=32, kernel_width=4,
                                       history_tokens=size)
