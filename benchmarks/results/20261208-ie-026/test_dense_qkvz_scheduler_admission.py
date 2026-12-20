from array import array
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from hashlib import sha256

import dense_qkvz_scheduler_admission as m


class SchedulerSignal(unittest.TestCase):
    def test_token_buffer_digest(self):
        ids = list(range(128))
        self.assertEqual(m.prompt_digest(array("i", ids)), m.prompt_digest(ids))
        for bad in ([], [False]*128, [-1]*128, [2**31]*128):
            with self.assertRaises(ValueError):
                m.prompt_digest(bad)

    def test_commit_scope(self):
        salt = "c" * 32
        name = f"cmpl-ie026-a11-mixed-peer-{salt}-0-1234abcd"
        request = SimpleNamespace(req_id=name, prompt_token_ids=[0]*128, num_computed_tokens=0)
        output = SimpleNamespace(scheduled_new_reqs=[request], num_scheduled_tokens={name:128},
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[]), scheduled_spec_decode_tokens={})
        digest = sha256(json.dumps([0]*128,separators=(",",":")).encode()).hexdigest()
        with TemporaryDirectory() as tmp, patch.object(m, "PEER", digest):
            root = Path(tmp)
            m.signal_commit(root, output)
            self.assertFalse((root/m.SIGNAL).exists())
            (root/m.ARM).write_text(salt)
            request.num_computed_tokens=4
            with self.assertRaises(ValueError):
                m.signal_commit(root, output)
            request.num_computed_tokens=0
            m.signal_commit(root, output)
            rec=json.loads((root/m.SIGNAL).read_bytes())
            self.assertEqual(rec["stage"], "scheduler-commit")
            self.assertEqual(rec["salt"], salt)
