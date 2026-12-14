from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
paths = [root / f'{name}.json' for name in ('off-before', 'on', 'off-after')]
wires = [json.loads(path.read_text()) for path in paths]
assert all(wire['stable_solo'] for wire in wires)
files = sorted((root / 'observer').glob('packet-rank-*.json'))
ranks = [{}, {}]
for file in files:
    record = json.loads(file.read_text())
    rank = record.pop('rank')
    assert rank in (0, 1) and record['step'] not in ranks[rank]
    ranks[rank][record['step']] = record
assert set(ranks[0]) == set(ranks[1]) == set(range(len(ranks[0])))
assert ranks[0], 'No device packet receipts'
rank_match = True
same_slots = True
groups = Counter()
shapes = Counter()
single, paired = set(), set()
for step, row in ranks[0].items():
    other = ranks[1][step]
    same_slots &= row['cache_slots'] == other['cache_slots']
    rank_match &= all(row[key] == other[key] for key in row if key != 'cache_slots')
    assert row['graph_mode'] == 'NONE' and row['status'] == 'host_fixed_width'
    starts = row['query_starts']
    assert starts[0] == 0 and starts[-1] == row['real_rows'] == row['padded_rows']
    assert len(row['owners']) == len(set(row['owners'])) == len(starts)-1
    groups[len(row['cache_slots'])] += 1
    shapes[str(tuple(row['proposed_drafts']))] += 1
    for owner_index, (start, end) in enumerate(zip(starts, starts[1:])):
        positions = tuple(row['positions'][start:end])
        assert positions == tuple(range(positions[0], positions[0]+len(positions)))
        assert end-start == row['proposed_drafts'][owner_index]+1
        item = (positions, row['input_hmac'][owner_index])
        (single if len(row['owners']) == 1 else paired).add(item)
assert rank_match
field_matches = {}
for name, wire in zip(('on', 'off-after'), wires[1:], strict=True):
    field_matches[name] = {
        wave: {task: {field: value == wires[0]['cases'][wave]['fields'][task][field]
                      for field, value in fields.items()}
               for task, fields in case['fields'].items()}
        for wave, case in wire['cases'].items()
    }
print(json.dumps(dict(run=root.name, image=(root/'target/image-id.txt').read_text().strip(),
                      wire_sha256={p.stem: sha256(p.read_bytes()).hexdigest() for p in paths},
                      wire_bracket_exact=wires[0] == wires[1] == wires[2],
                      field_matches=field_matches,
                      counters={p.stem:{k:v['counters'] for k,v in w['cases'].items()}
                                for p,w in zip(paths,wires,strict=True)},
                      rank_records=list(map(len,ranks)), rank_semantics_match=rank_match,
                      rank_slot_vectors_match=same_slots, cache_group_counts=groups,
                      draft_width_shapes=shapes, shared_solo_paired_packet_signatures=len(single & paired),
                      packet_bundle_sha256=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()),
                 indent=2, allow_nan=False))
