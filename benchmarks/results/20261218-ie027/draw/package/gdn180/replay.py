"""Targeted BetterBench concurrent cases, original nonce sequence and request builder."""
import asyncio, json, random, sys, time
from pathlib import Path
from betterbench import runner, client
from betterbench.config import Config
from betterbench.corpus import load_corpus, nonce
from run_betterbench_receipted import Receipts, observe_delta

root = Path(sys.argv[1])
cfg = Config.load('standard.json')
corpus = load_corpus('../betterbench-pinned/corpus/v1')
flat = [p for ps in corpus.values() for p in ps]
rng = random.Random(99)
cases = {}
for index in range(112, 208):
    p = flat[(index - 112) % cfg.concurrency_requests % len(flat)]
    original = json.loads((Path(sys.argv[2])/f'request-{index:06d}.json').read_text())['record']
    assert p.id == original['prompt_id'], (index,p.id,original['prompt_id'])
    cases[index] = (p, rng.getstate(), original['prompt_tokens'])
    nonce(rng)
if root.name == 'preflight':
    print('matched', len(cases), 'corpus IDs')
    sys.exit(0)

journal = Receipts(root)
journal.write('run.start', dict(schema=1, utc_ns=time.time_ns()))
client._delta_text = observe_delta(client._delta_text)
runner.stream_chat = journal.observe_requests(runner.stream_chat, fingerprints=True)
async def call(i):
    prompt, state, tokens = cases[i]
    local = random.Random()
    local.setstate(state)
    response = await runner._one('http://127.0.0.1:18746/v1', 'qwen4-amd-mxfp4-smoke', prompt, cfg, local)
    if not response.ok or response.prompt_tokens != tokens:
        raise ValueError(f'bad receipt {i}: {response.ok}, {response.prompt_tokens} vs {tokens}')
    return response.completion_tokens

async def main():
    loop=asyncio.get_running_loop()
    original=client._delta_text
    marker=Path('trace/active')
    for i in (180,):
        for mode in ('solo-off','solo','late-off','late-36','late-36-repeat','late-36-control'):
            event=asyncio.Event()
            count=0
            def delta(data):
                nonlocal count
                result=original(data)
                if result:
                    count+=1
                    if count==(36 if mode.startswith('late-36') else 24):
                        loop.call_soon_threadsafe(event.set)
                return result
            client._delta_text=delta
            start=journal.next_request+1
            if not mode.endswith(('off','control')):
                marker.write_text(f'{i}-{mode}')
            try:
                task=asyncio.create_task(call(i))
                if mode.startswith('late'):
                    await (asyncio.sleep(0.5) if mode in ('late-time','late-off') else asyncio.wait_for(event.wait(),15))
                    assert not task.done()
                    lengths=await asyncio.gather(task,call(i+1))
                else:
                    lengths=[await task]
                row=json.loads((root/f'request-{start:06d}.json').read_text())['record']
                assert row['prompt_id']==cases[i][0].id
                print(mode,i,start,lengths,flush=True)
            finally:
                marker.unlink(missing_ok=True)
asyncio.run(main())
journal.write('run.complete',dict(elapsed_ns=time.monotonic_ns()-journal.started))
