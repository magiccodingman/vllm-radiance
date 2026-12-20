#!/usr/bin/env python3
"""CPU negative controls for the client-shaped wire gate itself."""
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import json
import unittest
from unittest.mock import patch
from run_client_tool_gate import PACKAGE, collect_stream, fixtures, validate


def call(args=None, name='keypress'):
    if args is None:
        args = {'reasoning': 'Synthetic', 'confidence': 1, 'stepComplete': True, 'keys': ['TAB']}
    return {'function': {'name': name, 'arguments': json.dumps(args)}}


class GateContracts(unittest.TestCase):
    def test_long_replay_requires_both_package_routes(self):
        import run_long_context_tool_replay as replay

        cases = replay.package_cases()
        self.assertCountEqual([name for name, _ in cases], ["package_auto", "package_strict"])
        for incomplete in ([], cases[:1], cases[1:], cases + cases[:1]):
            with patch.object(replay, "fixtures", return_value=incomplete):
                with self.assertRaises(ValueError):
                    replay.package_cases()
        for name, body in cases:
            body["tools"][0]["function"]["strict"] = name != "package_strict"
            with patch.object(replay, "fixtures", return_value=cases):
                with self.assertRaises(ValueError):
                    replay.package_cases()
            body["tools"][0]["function"]["strict"] = name == "package_strict"

    def test_long_preflight_is_offline(self):
        import run_long_context_tool_replay as replay

        with patch("sys.argv", ["replay", "--preflight"]), patch.object(replay, "post") as post:
            self.assertEqual(replay.main(), 0)
            post.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "bin"
            staged.mkdir()
            for script in ("run_long_context_tool_replay.py", "run_client_tool_gate.py"):
                shutil.copy(Path(__file__).with_name(script), staged)
            result = subprocess.run(
                [sys.executable, "-B", str(staged / "run_long_context_tool_replay.py"), "--preflight"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("tool-schema-multitool.json", result.stderr)

    @unittest.skipUnless(shutil.which('jq'), 'shell gate requires jq')
    def test_single_click_fixture(self):
        script = Path(__file__).with_name('run_tool_schema_gate.sh')
        args = dict(ref='e12', confidence=1, reasoning='OK', stepComplete=True)
        click = dict(type='function', **call(args, 'click'))
        cases = [
            ([click], 'tool_calls', 1, True),
            ([click, click], 'tool_calls', 1, False),
            ([click, call()], 'tool_calls', 1, False),
            ([click], 'length', 1, False),
            ([click], 'tool_calls', 2, False),
        ]
        for change in (dict(stepFailed=True), dict(stepComplete=False),
                       dict(stepFailed=None), dict(extra=1), dict(ref='e13')):
            action = dict(type='function', **call(args | change, 'click'))
            cases.append(([action], 'tool_calls', 1, False))
        with tempfile.TemporaryDirectory() as root:
            curl = Path(root) / 'curl'
            curl.write_text('#!/bin/sh\necho "$REPLY_JSON"\n')
            curl.chmod(0o700)
            for i, (calls, finish, count, expected) in enumerate(cases):
                choice = dict(finish_reason=finish, message=dict(tool_calls=calls))
                run = Path(root) / str(i)
                env = dict(os.environ, PATH=root + ':' + os.environ['PATH'],
                           MODEL_NAME='fixture', RUN_DIR=str(run), ATTEMPTS='1',
                           REPLY_JSON=json.dumps(dict(choices=[choice] * count)))
                with self.subTest(case=i):
                    result = subprocess.run(['bash', script], env=env, capture_output=True)
                    row = json.loads((run / 'results.jsonl').read_text())
                    self.assertIs(row['completed_click'], expected)
                    summary = json.loads((run / 'summary.json').read_text())
                    self.assertEqual(summary['completed_clicks'], int(expected))
                    self.assertEqual(result.returncode, int(not row['pass']), result.stderr)
                    if i == 1:
                        self.assertTrue(row['pass'])  # Preserve historical schema scoring.

    def test_valid_parallel(self):
        self.assertEqual(validate('keypress_parallel', [call(), call()], 'tool_calls'), [])

    def test_bad_first_and_second_calls(self):
        for index in (0, 1):
            calls = [call(), call()]
            calls[index]['function']['arguments'] = '{"reasoning": broken'
            self.assertTrue(validate('keypress_parallel', calls, 'tool_calls'))

    def test_types_unknown_tool_missing_fields(self):
        bad = [call({}, 'keypress'), call(name='unknown'), call({'keys': 'TAB'}),
               call({'reasoning': 'x', 'confidence': True, 'stepComplete': 'true', 'keys': ['TAB']})]
        for value in bad:
            self.assertTrue(validate('keypress_auto', [value], 'tool_calls'))

    def test_missing_and_truncated(self):
        self.assertTrue(validate('keypress_auto', [], 'stop'))
        self.assertTrue(validate('keypress_auto', [call()], 'length'))
        self.assertTrue(validate('keypress_parallel', [call()], 'tool_calls'))

    def test_package_native_and_stringified(self):
        self.assertEqual(validate('package_auto', [call(PACKAGE, 'package_probe')], 'tool_calls'), [])
        for bad in ({'request': json.dumps(PACKAGE['request'])}, {'request': {'items': []}}):
            self.assertTrue(validate('package_auto', [call(bad, 'package_probe')], 'tool_calls'))

    def test_actual_auto_and_int64_fixture(self):
        cases = dict(fixtures())
        auto = cases['package_auto']
        self.assertEqual(auto['tool_choice'], 'auto')
        self.assertNotIn('strict', auto['tools'][0]['function'])
        bound = auto['tools'][0]['function']['parameters']['properties']['request']['properties']['expectedVersion']
        self.assertIsInstance(bound['maximum'], float)
        self.assertEqual(bound['maximum'], float(2**63))
        self.assertTrue(cases['package_strict']['tools'][0]['function']['strict'])

    def test_stream_fragments_every_call(self):
        calls = [call(), call()]
        lines = []
        for index, c in enumerate(calls):
            arg = c['function']['arguments']
            for f in ({'name': 'keypress', 'arguments': arg[:10]}, {'arguments': arg[10:]}):
                event = {'choices': [{'delta': {'tool_calls': [{'index': index, 'function': f}]}}]}
                lines.append(('data: ' + json.dumps(event) + '\n').encode())
        lines.extend([b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n', b'data: [DONE]\n'])
        reconstructed, finish = collect_stream(lines, io.StringIO())
        self.assertEqual(reconstructed, calls)
        self.assertEqual(validate('keypress_parallel', reconstructed, finish), [])
        with self.assertRaises(ValueError):
            collect_stream(lines[:-1], io.StringIO())
        with self.assertRaises(ValueError):
            collect_stream([b'data: {"error":"synthetic"}\n'], io.StringIO())


if __name__ == '__main__':
    unittest.main()
