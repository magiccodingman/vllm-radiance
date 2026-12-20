import json
import shutil
import tempfile
import unittest
from pathlib import Path

from startup_report import report
from startup_signal import COUNTS, SECONDS


class StartupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "first"
        self.d.mkdir()
        gate = self.d.parent / "gate"
        gate.mkdir()
        shutil.copy(Path(__file__).parent / "gate/smoke.py", gate)
        self.rows = [{"stage": "models", "result": {"data": [{"id": "qwen4-dev", "max_model_len": 131072}]}}]
        for stage, prompt, tokens, finish, message in (
            ("chat", 37, 3, "stop", {"content": "Tokyo"}),
            ("reasoning", 44, 96, "length", {"reasoning": "test"}),
            ("tool", 177, 28, "tool_calls", {"tool_calls": [
                {"function": {"name": "lookup_city", "arguments": '{"city":"Tokyo"}'}}]}),
            ("stream", 11, 64, None, None),
        ):
            result = {"usage": {"prompt_tokens": prompt, "completion_tokens": tokens}}
            if message:
                result["choices"] = [{"finish_reason": finish, "message": message}]
            else:
                result.update(first_s=1, last_s=2)
            self.rows.append(dict(stage=stage, result=result))

    def run_report(self, seconds=2.0):
        (self.d / "stages.jsonl").write_text("".join(json.dumps(row)+"\n" for row in self.rows))
        (self.d / "before").write_text("".join(
            f'vllm:{k}{{engine="0",model_name="qwen4-dev"}} {v}\n'
            for k, v in {**COUNTS, SECONDS: seconds}.items()))
        return report(self.d)

    def test_warning_is_separate_from_quality(self):
        self.assertFalse(self.run_report(1.99)["slow_start_signal"])
        result = self.run_report()
        self.assertTrue(result["slow_start_signal"])
        self.assertEqual(result["reasoning_finish"], "length")
        self.assertFalse(result["reasoning_answer_graded"])

    def test_wrong_profile(self):
        self.rows[0]["result"]["data"][0]["max_model_len"] = 8192
        with self.assertRaises(ValueError):
            self.run_report()

    def test_reject_spliced_run(self):
        self.rows.append(self.rows[-1])
        with self.assertRaises(ValueError):
            self.run_report()

    def test_bad_counts(self):
        self.rows[-1]["result"]["usage"]["completion_tokens"] = 63
        with self.assertRaises(ValueError):
            self.run_report()


if __name__ == "__main__":
    unittest.main()
