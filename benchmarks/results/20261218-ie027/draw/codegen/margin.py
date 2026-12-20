import json,hashlib
from pathlib import Path
from run_betterbench_receipted import summarize
r=Path("draft")
j=summarize(r/'receipts')
assert j['status']=='complete' and j['requests']=={'ok':12}
controls=list(map(json.loads,Path("../ie027-codegen-OzfXDYPD/draft/focus.jsonl").read_text().splitlines()))
rows=list(map(json.loads,(r/'focus.jsonl').read_text().splitlines()))
assert len(rows)==8
probes=[]
for i,(x,n) in enumerate(zip(rows,[1,3,4,6,8,9,11,12])):
 paired=i in (1,3,4,6)
 rec=json.load(open(r/'receipts'/f'request-{n:06d}.json'))['record']
 assert rec['prompt_id']=='code-gen-medium' and rec['ok'] and rec['completion_tokens']==len(x['ids'])==600
 assert x['ids']==controls[3 if paired else 0]
 if paired:
  peer=json.load(open(r/'receipts'/f'request-{n-1:06d}.json'))['record']
  assert peer['prompt_id']=='chat-medium' and max(a['offset_ns']+a['ttft_ms']*1e6 for a in (rec,peer))<min(a['offset_ns']+a['elapsed_ns'] for a in (rec,peer))
 assert len(x['scores'])==(600 if 2<=i<=5 else 0)
 for k,score in enumerate(x['scores']):
  assert score['token']=='token_id:'+str(x['ids'][k])
  assert score['token']==score['top_logprobs'][0]['token'] or score['logprob']==score['top_logprobs'][0]['logprob']
 probes.append(dict(n=n,paired=paired,receipt=rec,ids_sha256=hashlib.sha256(json.dumps(x['ids']).encode()).hexdigest(),score_count=len(x['scores']),chunk_ends=[t for t in x['chunks'] if 355<=t<=375]))
a,b=rows[2:4]
assert all(rows[p]['scores'][:407]==rows[q]['scores'][:407] for p,q in ((2,5),(3,4)))
assert next(k for k in range(600) if a['ids'][k]!=b['ids'][k])==406
diff=[k for k in range(407) if a['scores'][k]!=b['scores'][k]]
print(json.dumps(dict(run=Path.cwd().name,manifest=hashlib.sha256((r/'inputs.sha256').read_bytes()).hexdigest(),journal=j,probes=probes,score_differences=diff,top={k:[v['scores'][k]['top_logprobs'] for v in (a,b)] for k in [107,276,363,364,405,406]}),indent=2))
