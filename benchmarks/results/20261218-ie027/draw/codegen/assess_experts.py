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
second=read("../ie027-group-QJAjN6O0/draft/focus.jsonl")
assert len(second)==8
for i,(a,b) in enumerate(zip(second,on)):
    assert a['ids']==b['ids'] and a['scores'][:407]==b['scores'][:407],i
for i in range(1,13):
    file=f'receipts/request-{i:06d}.json'
    a,b=[json.load(open(prefix+file))['record'] for prefix in ('../ie027-group-QJAjN6O0/draft/','draft/')]
    assert all(a[k]==b[k] for k in ['messages_sha256','prompt_tokens','completion_tokens','finish_reason','text_sha256']),i
records=[json.loads(line) for line in sys.stdin]
result=dict(session=Path.cwd().name,files={p:sha(p) for p in ('sites.py','model.py','test_sites.py','unmarked.py','run.sh','runner.orig','model_runner.py','peer_head.py','replay.py','draft/inputs.sha256')},matched_ids=8,matched_receipts=12,ranks={})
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
            if pos != 484:
                assert len(r['sites'])==9 and all(len(x)==4 for x in r['sites'].values())
                assert r['bounds'][owner]<=r['token_index']<r['bounds'][owner+1]
            groups[mode][pos]=r # dict(call=r["call"],index=r.get("token_index"),

    result['ranks'][rank]=groups


    result['ranks'][rank]={}
    for pos in range(436,444):
        a,b,c,d=[g[pos] for g in groups.values()]
        def dif(x,y):
            return [(k,j) for k in sorted(x['sites'],key=int) for j in range(4) if x['sites'][k][j]!=y['sites'][k][j]]
        for row in [a,b,c,d]:
            assert [w for h,w in row['shapes']]==[256,1,512,2048,2048,2048]
            assert all(h==row['rows'] for h,w in row['shapes'])
        def ops(x,y):
            return [k for k,v,w in zip(('router','gate','up','down','shared','combined'),x['ops'],y['ops']) if v!=w]
        result['ranks'][rank][pos]=dict(slots=[x['token_index'] for x in (a,b,c,d)],first=dif(a,b)[:1],solo_repeat=ops(a,d),peer_repeat=ops(b,c),cross=ops(a,b),cross2=ops(a,c))
result["peers"]=[]
for i in (1,4,5,7):
    rec=json.load(open(f"draft/peers/receipts/request-{i:06d}.json"))['record']
    assert rec['prompt_tokens']==79
    result['peers'].append(rec['text_sha256'])
result['files']['adapt.py']=sha('adapt.py')
print(json.dumps(result,indent=2))
