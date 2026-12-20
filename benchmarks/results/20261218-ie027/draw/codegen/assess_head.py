import json,hashlib,sys
from pathlib import Path
def read(p):return [json.loads(line) for line in Path(p).read_text().splitlines()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
off=read('../ie027-margin-oDpnz4EN/draft/focus.jsonl')
on=read('draft/focus.jsonl')
assert len(off)==len(on)==8
for i,(a,b) in enumerate(zip(off,on)):
    assert a['ids']==b['ids'] and len(b['ids'])==600
    assert a['scores'][:407]==b['scores'][:407], i
for i in range(1,13):
    file=f'draft/receipts/request-{i:06d}.json'
    a,b=[json.load(open(prefix+file))['record'] for prefix in ('../ie027-margin-oDpnz4EN/','')]
    assert all(a[k]==b[k] for k in ['messages_sha256','prompt_tokens','completion_tokens','finish_reason','text_sha256']),i
records=[json.loads(line) for line in sys.stdin]
result=dict(session=Path.cwd().name,files={p:sha(p) for p in ('runner.orig','model_runner.py','peer_head.py','replay.py','draft/inputs.sha256')},matched_ids=8,matched_receipts=12,ranks={})
for rank in (0,1):
    groups={}
    for mode,idx in [('scores-solo',2),('scores-medium',3),('scores-medium2',4),('scores-solo2',5)]:
        ids=on[idx]['ids']
        rows=[r for r in records if r['rank']==rank and r['mode']==mode]
        groups[mode]={}
        for pos in [*range(436,444),484]:
            hits=[r for r in rows if r['position']==pos and r['consumed']==ids[pos-79]]
            assert len(hits)==1,(mode,pos,len(hits))
            r=hits[0]
            assert len(r['taps'])==6 and r['head']['sha256']==r['taps'][-1]
            assert r['owners']==[79] or sorted(r['owners'])==[79,111]
            owner=r['owners'].index(79)
            slot=r['row']-r['offsets'][owner]
            assert 0<=slot<4
            for t in range(pos-slot,pos+1):
                assert any(v['call']==r['call'] and v['position']==t and v['consumed']==ids[t-79] for v in rows),(mode,t)
            groups[mode][pos]=r
    result['ranks'][rank]=groups
print(json.dumps(result,indent=2))
