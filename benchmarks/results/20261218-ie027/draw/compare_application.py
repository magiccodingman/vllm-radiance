"""Compare captured source without executing it or assigning historical grades."""
from pathlib import Path
import hashlib
import json
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def collect(folder):
    scope = (folder / 'application-scope.json').read_bytes()
    if sha(scope) != '8403ee653301fbab2acd6c1f768c44a65001f079d09a8b26750238c06d9c8343':
        raise ValueError('Scope mismatch')
    contracts = (folder / 'clarified-contracts.json').read_bytes()
    if sha(contracts) != 'abb6dc2d91c598e1348a4a296ce3661f7f82ad9f1c96c8814f29278d7f65e511':
        raise ValueError('Contract mismatch')
    raw = (folder / 'application-results.jsonl').read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    if [r['task'] for r in rows] != json.loads(scope)['tasks']:
        raise ValueError('Incomplete or reordered capture')
    return rows, sha(raw)


def compare(archive, direct, draft):
    out = {'graded': False, 'receipts': {}, 'cases': []}
    arms = {}
    for key, folder in [('archived', archive), ('direct', direct), ('draft', draft)]:
        rows, digest = collect(folder)
        arms[key] = rows
        out['receipts'][key] = digest
        if key == 'archived':
            continue
        if any(r['status'] not in ('pending-grade', 'cutoff') for r in rows):
            raise ValueError('Unexpected capture status')
        out[key] = dict(seconds=sum(r['seconds'] for r in rows),
                        completion_tokens=sum(r['usage']['completion_tokens'] for r in rows))
    for i, (old, a, b) in enumerate(zip(*arms.values(), strict=True)):
        item = dict(index=i, same_response=a['response'] == b['response'],
                    same_finish=a['finish'] == b['finish'], archived_status=old['status'])
        for key, r in [('direct', a), ('draft', b)]:
            item[key] = dict(finish=r['finish'], response_sha256=sha(r['response'].encode()),
                             reasoning_chars=r['reasoning_chars'],
                             prompt_tokens=r['usage']['prompt_tokens'],
                             completion_tokens=r['usage']['completion_tokens'],
                             same_as_archive=r['response'] == old['response'] if old.get('response') else None)
        out['cases'].append(item)
    return out


if __name__ == '__main__':
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
