"""Targeted BetterBench concurrent cases, original nonce sequence and request builder."""
import asyncio, json, random, sys, time
from pathlib import Path
from betterbench import runner
import wire_client as client
runner.stream_chat = client.stream_chat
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
    for name, indices, width in [
        ('solo',[163],1),
        ('queued',range(160,166),4),
        ('chat',[161,163],2),
        ('medium',[162,163],2),
        ('queued-repeat',range(160,166),4),
        ('solo-repeat',[163],1)
    ]:
        sem=asyncio.Semaphore(width)
        async def worker(i):
            async with sem:
                return await call(i)
        start=journal.next_request+1
        await asyncio.gather(*(worker(i) for i in indices))
        for num,i in enumerate(indices,start):
            row=json.loads((root/f"request-{num:06d}.json").read_text())["record"]
            old=json.loads((Path("../ie027-fourstandard-3d4bGMr2/draft/receipts")/f"request-{i:06d}.json").read_text())["record"]
            assert row["messages_sha256"]==old["messages_sha256"]
            if i==163:
                print(name,num,row["text_sha256"],row["completion_tokens"],flush=True)
asyncio.run(main())
journal.write("run.complete",dict(elapsed_ns=time.monotonic_ns()-journal.started))
