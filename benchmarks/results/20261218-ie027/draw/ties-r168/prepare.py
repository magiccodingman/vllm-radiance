from pathlib import Path
from hashlib import sha256
from install import install
import peer_head as t

install(Path('v1_worker_gpu_model_runner.py'))
prefix='/usr/local/lib/python3.14/dist-packages/vllm/'
binds=[('model_runner.py','v1/worker/gpu/model_runner.py'),('peer_head.py','v1/worker/gpu/peer_head.py')]
def edit(src,name,pin,edits,dest):
    data=Path(src).read_bytes()
    assert sha256(data).hexdigest()==pin
    code=data.decode()
    for key,extra in edits:
        assert code.count(key)==1
        code=code.replace(key,extra+key)
    compile(code,name,'exec')
    Path(name).write_text(code)
    binds.append((name,'models/qwen4_exp/amd/'+dest))

edit('models_qwen4_exp_amd_qsa.py','attn.py','0e992e0c05a59813da48ff0bf1967fa8a11e57a325386f31c39bc2f10ccbeb60',[
 ('        selected, main_outputs = self.indexer(','''        from vllm.v1.worker.gpu import peer_head
        peer_head.layer = int(self.layer_name.split(".layers.")[-1].split(".")[0])
'''),('        if selected.shape != (','        peer_head.layer = None\n')],'qsa.py')
edit('models_qwen4_exp_amd_ops_qsa.py','ops.py','7a3891822f9121ef188ab3d080665b0fa8ef435b94bc96bbaa7ccac3f7831708',[
 ('        expand_qsa_block_indices_cuda(\n            blocks,','''        if rows == 1 and not has_prefill:
            from vllm.v1.worker.gpu import peer_head
            peer_head.snapshot(logits, visible_blocks, blocks, query_positions, token_to_req)
''')],'ops/qsa.py')
p=Path('direct/compose.yml')
a=p.read_text().replace('ie027-queuesample-TcmYPN6K','ie027-qties-VRfsApGC')
key='    volumes:\n'
assert a.count(key)==1
p.write_text(a.replace(key,key+''.join(f'      - {Path.cwd()}/{s}:{prefix}{d}:ro\n' for s,d in binds)+f'      - {Path.cwd()}/trace:/ie027-trace:rw\n'))
p=Path("run.sh")
a=p.read_text().replace('ie027-queuesample-TcmYPN6K','ie027-qties-VRfsApGC').replace('for lane in direct draft;', 'for lane in direct;').replace(' ie027-qties-VRfsApGC-draft)',')')
a=a.replace('  timeout -k 5 240 python3', '  echo full > "$r/trace/enabled"\n  timeout -k 5 240 python3')
a=a.replace('  for i in 0 1; do','  for i in 0 1; do\n    if [[ $i == 0 ]]; then echo a; else echo b; fi > "$r/trace/enabled"')
a=a[:a.index('  timeout -k 5 150 python3 -B "$r/observe.py" raw')]+a[a.index('  curl -fsS --max-time 4 http://127.0.0.1:18746/metrics >'):]
a=a.replace("for i in 0 1;","for i in 0 1 2 3;").replace('if [[ $i == 0 ]]; then echo a; else echo b; fi', 'names=(a b c d); echo "${names[$i]}"')
p.write_text(a)
