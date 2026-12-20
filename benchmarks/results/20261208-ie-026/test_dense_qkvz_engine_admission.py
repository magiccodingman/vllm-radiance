from hashlib import sha256
import json
from pathlib import Path
from queue import Queue,Empty
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import dense_qkvz_engine_admission as m


class Admissions(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.nonce="a"*32
        self.core=SimpleNamespace(has_work=lambda:False,is_running=lambda:True,_deferred_inputs=[],
                    input_queue=Queue(),aborts_queue=Queue(),_ie026_stock_client=Mock())
        self.items={}
        for name, length in (("focal",2164),("peer",128)):
            tokens=[1]*length
            digest=sha256(json.dumps(tokens,separators=(",",":")).encode()).hexdigest()
            ctx=patch.object(m,name.upper(),digest)
            ctx.start();self.addCleanup(ctx.stop)
            self.items[name]=(SimpleNamespace(request_id=f"cmpl-ie026-a11-mixed-{name}-{self.nonce}-0-1234abcd",
                                        prompt_token_ids=tokens), 42)

    def arm(self):
        (self.root/m.ARM).write_text(self.nonce)

    def pair(self):
        self.arm()
        self.core.input_queue.put(("ADD",self.items["peer"]))
        m.dispatch(self.core,"ADD",self.items["focal"],self.root,"ADD")

    def signal(self):
        (self.root/m.SIGNAL).write_text(json.dumps(dict(salt=self.nonce,stage="scheduler-commit",
                                                        rows=128,peer_prompt_sha256=m.PEER)))

    def test_original_native_objects_consecutive(self):
        self.pair()
        self.assertIs(self.core._ie026_stock_client.call_args.args[1],self.items["peer"])
        self.signal()
        m.release(self.core,self.root,"ADD")
        self.assertIs(self.core._ie026_stock_client.call_args.args[1],self.items["focal"])
        self.assertEqual(self.core._ie026_stock_client.call_count,2)

    def test_unarmed_bypass_and_missing_phase(self):
        m.dispatch(self.core,"ADD",self.items["focal"],self.root,"ADD")
        self.assertEqual(self.core._ie026_stock_client.call_count,1)
        self.pair()
        with self.assertRaises(FileNotFoundError):
            m.release(self.core,self.root,"ADD")

    def test_stale(self):
        self.pair();self.signal();(self.root/m.ARM).write_text("f"*32)
        with self.assertRaisesRegex(ValueError,"stale"):
            m.release(self.core,self.root,"ADD")

    def test_cancellation(self):
        self.pair();self.signal();self.core.aborts_queue.put([self.items["focal"][0].request_id])
        with self.assertRaisesRegex(ValueError,"cancellation"):
            m.release(self.core,self.root,"ADD")

    def test_timeout(self):
        self.arm();self.core.input_queue.get=Mock(side_effect=Empty())
        with self.assertRaises(TimeoutError):
            m.dispatch(self.core,"ADD",self.items["peer"],self.root,"ADD")
        self.core._ie026_stock_client.assert_not_called()
