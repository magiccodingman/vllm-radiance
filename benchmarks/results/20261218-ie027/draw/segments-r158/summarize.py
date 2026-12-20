from pathlib import Path
import json, hashlib
out = {}
for name in ('first','second'):
    d = Path(name)
    history = json.loads((d/'history.json').read_text())
    assert history['passed'] and history['binding']=='dec09_draft'
    logs = (d/'start.log').read_text().splitlines()
    m = [s for s in logs if "IE027 graph export" in s]
    assert len(m) == 4
    shapes = {}
    for rank in (0,1):
        for n in (4,8):
            p=d/f'ie027-{rank}-{n}.dot'
            raw=p.read_bytes()
            assert raw.startswith(b'digraph') and raw.rstrip().endswith(b'}')
            shapes[p.name] = dict(sha256=hashlib.sha256(raw).hexdigest(),
                nodes=raw.count(b'"[style='), edges=raw.count(b' -> '),
                dtod={k:raw.count(f'(DtoD,{k})'.encode()) for k in (8192,16384,32768)})
    waves = {}
    for c in (1,2):
        for t in ('warm','measured','second','third'):
            p = d/f'c{c}-{t}.json'
            r = json.loads(p.read_bytes())
            assert r['completed']==r['submitted']==c and not r['server_metric_error']
            delta = r['server_metric_deltas']
            def metric(k):
                v, = [v for key,v in delta.items() if key.split('{')[0]==k]
                return v
            waves[p.stem] = dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                decode=r['median_request_decode_tps'],aggregate=r['aggregate_output_tps'],
                proposed=metric('spec_decode_num_draft_tokens_total'),
                accepted=metric('spec_decode_num_accepted_tokens_total'),
                pairs=sorted((a['prompt_ids_sha256'],a['output_ids_sha256']) for a in r['requests']))
    import re
    from statistics import median
    times = {0:{},1:{}}
    for line in (d/'server.log').read_text().splitlines():
        match = re.search(r'IE027 intervals rank=(\d) step=(\d+) ms=(\[[0-9., ]+\])',line)
        if match:
            rank,step,values = match.groups()
            samples = json.loads(values)
            assert all(0 < t < 200 for t in samples)
            times[int(rank)][int(step)] = samples
    sections = {}
    for rank, series in times.items():
        assert len(series) >= 60
        sections[rank] = dict(samples=len(series), median_span=median(map(sum,series.values())),
                              median_ms=list(map(median,zip(*series.values(),strict=True))))
    out[name]=dict(sections=sections,exports=shapes,waves=waves,markers=m,footprint=[s for s in logs if 'Graph capturing finished' in s])
prior = json.loads(Path('../ie027-topology-sGYPWCcc/report.json').read_text())
for lane in out.values():
    for key, wave in lane['waves'].items():
        for control in prior.values():
            assert all(json.loads(json.dumps(wave[k]))==control['waves'][key][k] for k in ('proposed','accepted','pairs'))
print(json.dumps(out,indent=2))
