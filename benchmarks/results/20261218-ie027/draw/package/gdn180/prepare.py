"""R49. Capture first-row landmarks from early_peer with graph-stable buffers."""
from pathlib import Path
from hashlib import sha256
m=Path("model.orig").read_text()
r=Path("original.py").read_text()
assert sha256(m.encode()).hexdigest()=="2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02"
assert sha256(r.encode()).hexdigest()=="4e02d7eb458e25a707f814b86cc069b6c38080dad7f6274bab8bfb1e1114d3f6"
layers=(1,)
anchor="        self.layer_idx = extract_layer_index(prefix)"
assert m.count(anchor)==1
m=m.replace(anchor,anchor+f"""
        if self.layer_idx in {layers}:
            self.register_buffer("_marks", torch.zeros((4, 2048), dtype=torch.bfloat16), persistent=False)
            self.register_buffer("_stamp", torch.zeros(1, dtype=torch.long), persistent=False)
            _landmarks[self.layer_idx] = self
""")
m+="\n_landmarks = {}\n"
for j,(anchor,name) in enumerate([("        if aux_taps is not None:", "block_input"),
 ("        mlp_hc = self.mlp_hyper_connection","attn_out"),
 ("        if self.use_sequence_parallel:\n            # MoE consumes","block_input"),
 ("        return hidden_states, mlp_out, injection","mlp_out")]):
    assert m.count(anchor)==1
    code=f"        if self.layer_idx in {layers}:\n            self._marks[{j}].copy_({name}[0])\n"
    if j==0:
        code+="            self._stamp.copy_(positions.reshape(-1)[:1])\n"
    m=m.replace(anchor,code+anchor)
point="        if self.masked_token_ids is not None:"
assert r.count(point)==1
r=r.replace(point,'''        from pathlib import Path as TracePath
        marker = TracePath("/ie027-trace/active")
        if marker.exists():
            import hashlib,json
            pos = int(input_batch.positions[input_batch.logits_indices[0]])
            if 94 <= pos <= 158:
                from vllm.models.qwen4_exp.amd.model import _landmarks
                rank = torch.distributed.get_rank()
                loc = list(map(int,input_batch.query_start_loc_np))
                def digest(x):
                    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                sites = {k: [int(v._stamp.item()), *[digest(row) for row in v.linear_attn._capture180.cpu()]]
                         for k,v in _landmarks.items()}
                with marker.with_name(marker.read_text().strip()+f"-{rank}.jsonl").open("a") as f:
                    print(json.dumps(dict(pos=pos,owner=hashlib.sha256(input_batch.req_ids[0].encode()).hexdigest()[:16],loc=loc,sites=sites,hidden=digest(sample_hidden_states[0]))),file=f)
''' + point)
for name,src in [("runner.py",r),("model.py",m)]:
    compile(src,name,"exec")
    Path(name).write_text(src)
g=Path("gdn.orig").read_text()
assert sha256(g.encode()).hexdigest()=="29b9a8059499896afac61d805905fa3c2527ae0d786a06ec293301c94631c59d"
anchor="        super().__init__(config, vllm_config, prefix)"
assert g.count(anchor)==1
g=g.replace(anchor,anchor+'''
        if ".layers.1." in "." + prefix:
            self.register_buffer("_capture180", torch.zeros((7,8192),dtype=torch.float32), persistent=False)
''')
for anchor,idx,names in [
    ("        use_fused_gdn_spec_decode = (",0,["hidden_states","mixed_qkvz","ba"]),
    ("            projected_states_qkvz = projected_states_qkvz.view(num_tokens, -1)",0,["hidden_states","projected_states_qkvz","projected_states_ba"]),
    ("        core_attn_out = self.norm(core_attn_out, z)",3,["core_attn_out","z"]),
    ("        output, _ = self.out_proj(core_attn_out.flatten(-2))\n        return output",5,["core_attn_out"]),
    ("        return output\n\n    def forward_hip(",6,["output"])]:
    assert g.count(anchor)==1,anchor
    pad=" "*(len(anchor)-len(anchor.lstrip()))
    code=pad+'if ".layers.1." in "." + self.prefix:\n'
    for j,name in enumerate(names,idx):
        code+=pad+f"    self._capture180[{j}, :{name}[0].numel()].copy_({name}[0].reshape(-1))\n"
    g=g.replace(anchor,code+anchor)
compile(g,"gdn.py","exec")
Path("gdn.py").write_text(g)
