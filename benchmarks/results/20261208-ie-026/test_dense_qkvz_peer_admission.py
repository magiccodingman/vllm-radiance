"""CPU controls for admission chronology, cross-wave isolation and request identity."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import MagicMock, patch

from dense_qkvz_peer_admission import ARM, SIGNAL, request_completion, signal_prefill


class Admission(unittest.TestCase):
    def test_preconnection_and_body_release_on_rank_zero_prefill(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            url = "http://127.0.0.1:18746/v1/completions"
            salt = "a"*32
            body = {"prompt":[123,456],"temperature":0,"cache_salt":salt+"-focal"}
            peer_body = {"prompt":[987],"temperature":0,"cache_salt":salt+"-peer"}
            conn = MagicMock()
            conn.getresponse.return_value.status = 200
            conn.getresponse.return_value.read.return_value = b'{"ok":true}'
            order = []
            conn.connect.side_effect = lambda: order.append("connect")
            def peer(method, called_url, payload, timeout):
                self.assertEqual((method,called_url,payload,timeout),("POST",url,peer_body,70))
                self.assertEqual((root/ARM).read_text(), salt)
                self.assertFalse(conn.request.called)
                order.append("peer")
                signal_prefill(root,1,[list(range(128))],lambda:"f"*64)
                self.assertFalse((root/SIGNAL).exists())
                signal_prefill(root,0,[list(range(128))],lambda:"f"*64)
                return {"peer":True}
            conn.request.side_effect=lambda *args,**kwargs:order.append("focal")
            barrier = Barrier(2)
            with patch("dense_qkvz_peer_admission.HTTPConnection",return_value=conn):
                with ThreadPoolExecutor(2) as executor:
                    focal=executor.submit(request_completion,root,salt,"focal",body,url,barrier,peer)
                    result=executor.submit(request_completion,root,salt,"peer",peer_body,url,barrier,peer)
                    self.assertEqual(focal.result(2),{"ok":True})
                    self.assertEqual(result.result(2),{"peer":True})
            self.assertEqual(order,["connect","peer","focal"])
            conn.request.assert_called_once_with("POST","/v1/completions",body=json.dumps(body).encode(),
                                                 headers={"Content-Type":"application/json"})
            self.assertFalse((root/ARM).exists())
            self.assertGreaterEqual(json.loads((root/"dense-focal-send.json").read_text())["peer_to_focal_ns"],0)

    def test_wrong_positions_and_stale_signal_fail_closed(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            salt="9"*32
            (root/ARM).write_text(salt)
            with self.assertRaisesRegex(ValueError,"logical token zero"):
                signal_prefill(root,0,[[1]*128],lambda:"f"*64)
            (root/SIGNAL).write_text("{}")
            with patch("dense_qkvz_peer_admission.HTTPConnection") as http:
                with self.assertRaisesRegex(ValueError,"stale"):
                    request_completion(root,salt,"focal",{},"http://127.0.0.1:18746/v1/completions",Barrier(1),None)
                http.return_value.request.assert_not_called()
            self.assertEqual((root/ARM).read_text(),salt)


if __name__ == "__main__":
    unittest.main()
