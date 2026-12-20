import json,re,datetime
from pathlib import Path
def summary(root):
    tool=root/'tool'
    meta=json.loads((tool/'summary.json').read_text())
    start=datetime.datetime.strptime(meta['run_id'][:15],'%Y%m%dT%H%M%S')
    end=datetime.datetime.strptime(meta['completed_utc'],'%Y-%m-%dT%H:%M:%SZ')
    samples=[]
    for line in (root/'server.log').read_text().splitlines():
        m=re.search(r'INFO (\d+-\d+ \d+:\d+:\d+) .*SpecDecoding metrics: .* Accepted: (\d+) tokens, Drafted: (\d+) tokens',line)
        if m:
            t=datetime.datetime.strptime(str(start.year)+'-'+m[1],'%Y-%m-%d %H:%M:%S')
            if start+datetime.timedelta(seconds=11)<=t<end:
                samples.append([m[1],int(m[2]),int(m[3])])
    return dict(meta=meta,seconds=(end-start).total_seconds(),outputs=sum(json.loads(p.read_text())['usage']['completion_tokens'] for p in (tool/'raw').glob('*.json')),interior_intervals=samples)
if __name__=='__main__':
    print(json.dumps({k:summary(Path(v)) for k,v in [('original','../ie027-directmix-bkbbiI9E/draft'),('draw','draft')]},indent=2))
