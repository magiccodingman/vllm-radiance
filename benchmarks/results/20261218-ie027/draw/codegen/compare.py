from pathlib import Path
from run_betterbench_receipted import summarize
import json,hashlib
def row(path,i):
 return json.loads((path/f'request-{i:06d}.json').read_text())['record']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
baseline=Path('../ie027-fourstandard-3d4bGMr2/draft/receipts')
other=Path('../ie027-hsastandard-QeiDXavy/draft/receipts')
plan=[('solo',[163]),('queued',list(range(160,166))),('chat',[161,163]),('medium',[162,163]),('queued-repeat',list(range(160,166))),('solo-repeat',[163])]
s={'run':Path.cwd().name,'reference':{n:row(p,163) for n,p in [('R66',baseline),('R132',other)]},'scripts':{n:digest(Path(n)) for n in ['replay.py','wire_client.py','run_betterbench_receipted.py','standard.json','run.sh']},'arms':{}}
fields=['text_sha256','finish_reason','completion_tokens']
def delta(a,b):
 assert a['messages_sha256']==b['messages_sha256'] and a['prompt_tokens']==b['prompt_tokens']
 return [k for k in fields if a[k]!=b[k]]
for lane in ('direct','draft'):
 d=Path(lane);folder=d/'receipts'
 j=summarize(folder)
 assert j['status']=='complete' and j['requests']=={'ok':18}
 samples=[json.loads(v) for v in (d/'counters.jsonl').read_text().splitlines()]
 out=s['arms'][lane]={'manifest':digest(d/'inputs.sha256'),'journal':j,'peak_running':max(x['num_requests_running'] for x in samples),'peak_waiting':max(x['num_requests_waiting'] for x in samples),'max_preemptions':max(x['num_preemptions_total'] for x in samples),'probes':{},'changes_from_R66':[],'changes_from_direct':[]}
 i=0
 for mode,ids in plan:
  group={}
  for idx in ids:
   i+=1
   r=row(folder,i);group[idx]=r
   diff=delta(r,row(baseline,idx))
   if diff:out['changes_from_R66'].append([mode,idx,diff,r,row(baseline,idx)])
   diff=delta(r,row(Path('direct/receipts'),i))
   if diff:out['changes_from_direct'].append([mode,idx,diff])
  focus=group[163]
  def interval(v):return (v['offset_ns']/1e6+v['ttft_ms'],(v['offset_ns']+v['elapsed_ns'])/1e6)
  t0,t1=interval(focus)
  peers={k:round(min(t1,interval(v)[1])-max(t0,interval(v)[0]),3) for k,v in group.items() if k!=163 and min(t1,interval(v)[1])>max(t0,interval(v)[0])}
  if len(ids)>1:assert peers
  out['probes'][mode]={'receipt':focus,'visible_overlap_ms':peers,'vs_solo':delta(focus,row(folder,1))}
reference=None
for name,arm in s['arms'].items():
 rows=[json.loads(line) for line in Path(name,'focus.jsonl').read_text().splitlines()]
 assert len(rows)==len(plan)
 for (mode,_),tokens in zip(plan,rows):
  if reference is None:reference=tokens
  entry=arm['probes'][mode]
  assert len(tokens)==entry['receipt']['completion_tokens']
  entry['id_sha256']=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
  entry['first_diff_vs_direct_solo']=next((i for i,(a,b) in enumerate(zip(reference,tokens)) if a!=b),None if len(reference)==len(tokens) else min(len(reference),len(tokens)))
print(json.dumps(s,indent=2))
