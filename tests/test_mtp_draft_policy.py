"""Reference checks for Radiance's per-request draft-width policy."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import radiance_draft


class DraftPolicyTests(unittest.TestCase):
    def test_mixed_confidence_and_ngram_rows(self):
        continuation = np.array([[0, 0, 0], [0, 0, 0], [30, 31, 32]])
        lengths = np.array([0, 0, 3])
        drafts = np.array([[10, 11], [20, 21], [30, 99]])
        state = {}
        with patch.object(radiance_draft, "TAU", 0.5):
            radiance_draft._observe_draft_slot(
                state, 0, np.array([0.1, 0.9, 0.9]), drafts[:, 0], continuation, lengths, 3, 2
            )
            self.assertEqual(state["stopped"].tolist(), [False, False, True])
            radiance_draft._observe_draft_slot(
                state, 1, np.array([0.1, 0.9, 0.9]), drafts[:, 1], continuation, lengths, 3, 2
            )
        self.assertTrue(state["stopped"].all())
        self.assertEqual(
            radiance_draft._assemble_draft_rows(drafts, state, continuation, lengths, 3),
            [[10], [20, 21], [30, 31, 32]],
        )

    def test_empty_draft_is_preserved_and_nonempty_row_keeps_first_token(self):
        state = {"sslot": [0, 0], "saction": [2, 2]}
        self.assertEqual(
            radiance_draft._assemble_draft_rows(
                [[], [40, 41]], state, np.zeros((2, 0)), [0, 0], 2
            ),
            [[], [40]],
        )

    def test_fixed_width_fallback_and_scope_cleanup(self):
        parallel = SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=1)
        scheduler = SimpleNamespace(async_scheduling=False)
        speculator = SimpleNamespace(
            method="mtp", draft_logits=None, use_local_argmax_reduction=False
        )
        runner = SimpleNamespace(
            speculator=speculator, pcp_manager=None, adaptive_verification=None,
            vllm_config=SimpleNamespace(parallel_config=parallel, scheduler_config=scheduler),
        )
        batch = SimpleNamespace(is_prefilling_np=np.array([False]))
        with patch.object(radiance_draft, "DYNAMIC", False):
            with radiance_draft.v2_policy_scope(runner, batch, 3) as policy:
                self.assertIsNone(policy)

        with patch.object(radiance_draft, "DYNAMIC", True):
            scheduler.async_scheduling = True
            self.assertIsNone(radiance_draft.v2_policy_for(runner, batch, 3))
            scheduler.async_scheduling = False
            self.assertIsNone(radiance_draft.v2_policy_for(runner, batch, 1))
            with patch.object(radiance_draft, "V2DraftPolicy") as factory:
                with self.assertRaisesRegex(ValueError, "simulated forward failure"):
                    with radiance_draft.v2_policy_scope(runner, batch, 3) as policy:
                        self.assertIs(policy, factory.return_value)
                        self.assertIs(speculator._radiance_policy, policy)
                        raise ValueError("simulated forward failure")
        self.assertIsNone(speculator._radiance_policy)
