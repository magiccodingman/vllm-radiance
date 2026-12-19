from pathlib import Path
import json, statistics as st
def read(p):
    return {line.split('{')[0]:float(line.split()[-1]) for line in p.read_text().splitlines() if line.startswith('vllm:') and '{' in line}
def summary(d):
    r=list(map(json.loads,(d/'monitor.jsonl').read_text().splitlines()))
    before,after=[read(d/f) for f in ('before','metrics')]
    def change(k):
        return after['vllm:'+k]-before['vllm:'+k]
    def cpu(k):
        return int(r[-1]['cpu'][k])-int(r[0]['cpu'][k])
    elapsed=r[-1]['t']-r[0]['t']
    n=change('spec_decode_num_drafts_total')
    assert (d/'matched').exists() and change('generation_tokens_total')==7860
    return dict(samples=len(r),cpu_cores=cpu('usage_usec')/1e6/elapsed,
        periods=cpu('nr_periods'),throttled=cpu('nr_throttled'),throttled_us=cpu('throttled_usec'),
        affinity=sorted(set(tuple(w[1]) for s in r for w in s['workers'])),
        median_gpu_mhz=[st.median(x['clocks'][i] for x in r)/1e6 for i in range(2)],
        median_busy=[st.median(x['busy'][i] for x in r) for i in range(2)],
        smoke_s=before['vllm:request_decode_time_seconds_sum'],
        rounds=n,accepted=change('spec_decode_num_accepted_tokens_total'),
        draft_tokens=change('spec_decode_num_draft_tokens_total'),
        preemptions=change('num_preemptions_total'),decode_s=change('request_decode_time_seconds_sum'),
        ms_per_round=1000*change('request_decode_time_seconds_sum')/n)

if __name__ == "__main__":
    print(json.dumps({p:summary(Path(p)) for p in ("first", "second")}, indent=2))
