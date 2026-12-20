"""Summarize two fresh depth runs and archived outcomes without benchmark answers."""
import hashlib
import json
from pathlib import Path
import sys

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def collect(path, archived=False):
    scope = path / 'scope.json'
    assert sha(scope) == '0d50a6ee997e6269aeae13c871c37ab70307f5d2aa59c451be5220520a798908'
    rows = [json.loads(line) for line in (path / 'results.jsonl').read_text().splitlines()]
    if archived:
        order = json.loads(scope.read_text())['tasks']
        rows.sort(key=lambda row: order.index(row['task']))
    assert [r['task'] for r in rows] == json.loads(scope.read_text())['tasks']
    assert len(rows) == 16 and all(r['kind'] == 'exact' for r in rows)
    return rows

def summary(path, rows):
    assert all(r['status'] in ('passed','failed') and r['finish'] == 'stop' for r in rows)
    assert sha(path / 'bench-depth.py') == '434af13e02ea78008d2e38ca83601c7274fe012c3fd9c139f36be3b44d942060'
    seconds = sum(r['seconds'] for r in rows)
    tokens = sum(r['usage']['completion_tokens'] for r in rows)
    return dict(receipt_sha256=sha(path / 'results.jsonl'), passed=sum(r['passed'] for r in rows),
                responses=len(rows), client_seconds=seconds, output_tokens=tokens,
                output_tokens_per_client_second=tokens/seconds)

if __name__ == '__main__':
    ref, direct, draft = map(Path, sys.argv[1:])
    history, a, b = collect(ref, archived=True), collect(direct), collect(draft)
    assert all(x['usage']['prompt_tokens'] == y['usage']['prompt_tokens'] for x,y in zip(a,b))
    details = [dict(index=i, archived=h['status'], direct=x['status'], draft=y['status'],
                    answer_equal=x['response']==y['response'],
                    completion_tokens_equal=x['usage']['completion_tokens']==y['usage']['completion_tokens'],
                    reasoning_chars_equal=x['reasoning_chars']==y['reasoning_chars'])
               for i,(h,x,y) in enumerate(zip(history,a,b,strict=True))]
    print(json.dumps(dict(direct=summary(direct,a), draft=summary(draft,b), cases=details),indent=2))
