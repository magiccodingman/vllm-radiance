import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import yaml

import fixture
import prepare
import trials


class Upgrade(unittest.TestCase):
    def test_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "trial"
            trials.render(root)
            plan = json.loads((root / "plan.json").read_text())
            self.assertFalse(plan["launch"])
            self.assertEqual(len(plan["trials"]), 22)
            for name, entry in plan["trials"].items():
                data = (root / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["configuration_sha256"])
                cfg, = yaml.safe_load(data)["models"].values()
                self.assertIn(f"tp{cfg['tp']}", name)
                self.assertEqual(cfg["kv-cache-dtype"], "i8")
                self.assertEqual("max-loras" in cfg, "-slots" in name)
                if cfg["num-speculative-tokens"]:
                    self.assertEqual(cfg["draft-hybrid"], "off")
                    self.assertEqual(cfg["draft-depth"], "fixed")
                if "auto" in name:
                    self.assertEqual(entry["architecture"], "auto.so")
                    self.assertEqual(cfg["draft-short-from"], 3)
                    self.assertEqual(cfg["num-speculative-tokens"], 15)

    def test_signed_pair(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "cards"
            with self.assertRaises(ValueError):
                fixture.from_source(Path(__file__), root)
            fixture.write_pair(dict(hidden_size=6656, vocab_size=202048, num_hidden_layers=52,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=128), root)
            def read(name):
                data = (root / name / "adapter_model.safetensors").read_bytes()
                size, = struct.unpack_from("<Q", data)
                return json.loads(data[8:8+size]), data[8+size:]
            first, a = read("plus")
            second, b = read("minus")
            self.assertEqual(first, second)
            self.assertEqual(len(first), 8)
            for key, item in first.items():
                start, end = item["data_offsets"]
                self.assertEqual(end-start, 2 * item["shape"][0] * item["shape"][1])
                mask = 128 if ".lora_B." in key else 0
                self.assertEqual(a[start:end:2], b[start:end:2])
                self.assertEqual(a[start+1:end:2], bytes(v ^ mask for v in b[start+1:end:2]))

    def test_source_drift(self):
        for text in ("", "xx"):
            with self.assertRaises(ValueError):
                prepare.replace(text, "x", "new")


class Diagnostics(unittest.TestCase):
    def test_vector_layer_range(self):
        import variants
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.gguf"
            variants.vector(path)
            blob = path.read_bytes()
            self.assertEqual(struct.unpack_from("<Q", blob, 8)[0], 51)
            self.assertIn(b"direction.51", blob)
            self.assertNotIn(b"direction.52", blob)

    def test_mixed_isolation(self):
        import review
        rows = []
        for rep in range(2):
            for name in ("", "test"):
                rows.append(dict(rep=rep, name=name, scores=[name]*3))
            for order in (["", "test"], ["test", ""]):
                rows.append(dict(order=order, mixed=order.copy()))
        self.assertEqual(review.adapters(rows)["mixed_exact"], 8)
        rows[-1]["mixed"].reverse()
        with self.assertRaisesRegex(ValueError, "mixed score mismatch"):
            review.adapters(rows)


class ContinuationReview(unittest.TestCase):
    def test_shared_prefix_boundary(self):
        import continuations as c
        a = dict(length=192, i=0, ids=[1, 2, 3], top=[[[1, 0], [2, -1]]] * 3)
        b = dict(a, ids=[1, 1, 4])
        result = c.compare([(a, a), (a, b)])
        self.assertEqual(result["identical_ids"], 1)
        self.assertEqual([f["offset"] for f in result["forks"]], [1])
        with self.assertRaises(ValueError):
            c.compare([(a, dict(a, length=2304))])
        with self.assertRaises(ValueError):
            c.panel([])

    def test_serial_plan_changes_only_capacity(self):
        import variants
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"trial"
            trials.render(root)
            variants.generate(root)
            base = yaml.safe_load((root/"muse-int4-efficient-tp1-auto.yaml").read_text())
            base["models"]["muse15"]["max-num-seqs"] = 1
            self.assertEqual(base, yaml.safe_load((root/"tp1-serial.yaml").read_text()))
            self.assertFalse((root/"tp2-serial.yaml").exists())


class StrictGate(unittest.TestCase):
    def test_score_only_drift_and_panel_identity(self):
        import continuations as c
        import gate

        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/"a", Path(d)/"b"
            rows = [
                dict(order=order, results=[
                    dict(i=i, length=n, ids=[0]*96,
                         top=[[[j, -j] for j in range(5)] for _ in range(96)])
                    for i in order])
                for n, order in c.waves()
            ]

            def write(path):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))

            write(a)
            write(b)
            self.assertTrue(gate.evaluate(a, b, False)["passed"])
            with self.assertRaisesRegex(ValueError, "wrong panel"):
                gate.evaluate(a, b, True)
            step = rows[-1]["results"][0]["top"][-1]
            step[-1][1] -= 0.01
            write(b)
            result = gate.evaluate(a, b, False)
            self.assertFalse(result["passed"])
            self.assertEqual(result["tests"]["between"]["identical_ids"], 28)
            step[-1][1] = float("nan")
            write(b)
            with self.assertRaisesRegex(ValueError, "invalid top"):
                gate.evaluate(a, b, False)

    def test_physical_width_guard(self):
        import wide_gate
        with tempfile.TemporaryDirectory() as d:
            log = Path(d)/"server.log"
            for text, error in [
                ("IVSTEP 1 15", "no witnessed"),
                ("IVSTEP 32 0", "wrong verification mode"),
                ("IVSTEP 32 1\nE planner failure", "server failure"),
            ]:
                log.write_text(text)
                with self.assertRaisesRegex(ValueError, error):
                    wide_gate.read(Path(d), True, True)

    def test_streaming_repeats(self):
        import copy
        import stream_gate as g

        waves = [dict(spec=f"{c},512,128,{r}", input="c"*64, tps=c*128, wall=1,
                      draft=[1,1], rows=[dict(digest="a"*64, decode=5, first=0.1)
                                        for _ in range(c)]) for c,r in g.SPECS]
        changed = copy.deepcopy(waves)
        changed[-1]["rows"][0]["digest"] = "b"*64
        self.assertFalse(g.compare(waves, changed)["passed"])
        self.assertTrue(g.compare(changed, waves)["passed"])
        with self.assertRaises(ValueError):
            g.compare(waves, changed[:-1])
        changed[-1]["input"] = "d"*64
        with self.assertRaisesRegex(ValueError, "prompt hashes"):
            g.compare(waves, changed)

        target = [dict(w, draft=[0, 0]) for w in waves]
        self.assertTrue(g.paired(target, waves)["passed"])
        # A unique thread can disagree across arms while passing the replay gate.
        lonely = copy.deepcopy(waves)
        lonely[-1]["rows"][31]["digest"] = "f"*64
        self.assertTrue(g.compare(target, lonely)["passed"])
        result = g.paired(target, lonely)
        self.assertFalse(result["passed"])
        self.assertEqual(result["compared"], 96)
        self.assertEqual(result["mismatches"], [dict(spec="32,512,128,22", thread=31)])
        with self.assertRaisesRegex(ValueError, "target-only"):
            g.paired(waves, waves)
        with self.assertRaisesRegex(ValueError, "no speculative"):
            g.paired(target, target)

    def test_wide_scores(self):
        import continuations as c

        for fan in (True, False):
            schedule = c.fan_waves() if fan else c.wide_waves()
            steps = 96 if fan else 24
            waves = [dict(order=order, results=[
                dict(i=i, length=n + (17 * (i % 4) if fan else 0),
                     ids=[0]*steps,
                     top=[[[j, -j] for j in range(5)] for _ in range(steps)])
                for i in order]) for n, order in schedule]
            c.panel(waves, wide=not fan, fan=fan)
            waves[-1]["results"][-1]["top"][-1][-1][1] = float("-inf")
            with self.assertRaisesRegex(ValueError, "invalid top"):
                c.panel(waves, wide=not fan, fan=fan)

    def test_boundary_rejects_score_only_drift(self):
        import boundary as b
        rows = [dict(i=i, length=n, prompt=str(i), ids=[0]*16,
                     top=[[[j,-j] for j in range(5)] for _ in range(16)])
                for i,n in enumerate(b.LENGTHS)]
        waves = [[r] for r in rows] + [rows, rows[::-1], rows[::2] + rows[1::2]]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results"
            lines = [json.dumps(w) for w in waves]
            path.write_text("\n".join(lines))
            self.assertFalse(b.compare([path]))
            tail = json.loads(lines[-1])
            tail[0]["top"][1][-1][1] -= .125
            lines[-1] = json.dumps(tail)
            path.write_text("\n".join(lines))
            self.assertEqual(b.compare([path]), [[str(path), 18, 0, True]])
            path.write_text("\n".join(lines[:-1]))
            with self.assertRaises(ValueError):
                b.compare([path])
