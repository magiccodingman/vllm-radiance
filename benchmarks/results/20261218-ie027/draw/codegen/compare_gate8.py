import json
from pathlib import Path
from hashlib import sha256
def receipt(base, i):
    return json.loads((base/'receipts'/f'request-{i:06}.json').read_text())['record']
def focus(base):
    return [json.loads(line)['ids'] for line in (base/'focus.jsonl').read_text().splitlines()]
reference=Path('../ie027-codegen-OzfXDYPD/direct')
old=Path('../ie027-experts-vZzzWTWU/draft')
root=Path('draft')
fields=('text_sha256','finish_reason','completion_tokens')
result=dict(run=Path.cwd().name,inputs=sha256((root/'inputs.sha256').read_bytes()).hexdigest(),panels={})
for panel,ids in [('',[163,162,163]*2+[162,163,163]*2),('peers',[163,162,164,163,163,164,163,162])]:
    rows=[]
    for i,idx in enumerate(ids,1):
        a=receipt(root/panel,i)
        b=receipt(old/panel,i)
        c=receipt(reference,1 if idx==163 else idx-158)
        assert a['messages_sha256']==b['messages_sha256']==c['messages_sha256']
        rows.append(dict(idx=idx,delta_prior=[k for k in fields if a[k]!=b[k]],
                         delta_direct=[k for k in fields if a[k]!=c[k]]))
    overlaps=[]
    for i in ([2,5,7,10] if not panel else [1,3,5,7]):
        a,b=[receipt(root/panel,j) for j in (i,i+1)]
        overlap=min(r['offset_ns']+r['elapsed_ns'] for r in (a,b))/1e6-max(r['offset_ns']/1e6+r['ttft_ms'] for r in (a,b))
        assert overlap>0
        overlaps.append(round(overlap,2))
    result['panels'][panel or 'primary']=dict(rows=rows,overlap_ms=overlaps)
solo=focus(old)[0]
result['first_id_difference_from_old_solo']=[next((i for i,(a,b) in enumerate(zip(seq,solo)) if a!=b),None) for seq in focus(root)]
assert len(solo)==600 and all(len(s)==600 for s in focus(root))
print(json.dumps(result,indent=2))
