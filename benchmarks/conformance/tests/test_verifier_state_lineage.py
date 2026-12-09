from dataclasses import replace
import unittest

from qwen_r9700_lab.verifier_row_ownership import query_spans
from qwen_r9700_lab.verifier_state_lineage import StateLifetime, StateVersion, require_state_lineage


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
