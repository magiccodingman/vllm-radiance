from pathlib import Path
from hashlib import sha256
m=Path("model.orig").read_text()
r=Path("runner.orig").read_text()
assert sha256(m.encode()).hexdigest()=="2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02"
layers=(27,)
anchor="        self.layer_idx = extract_layer_index(prefix)"
assert m.count(anchor)>=1
m=m.replace(anchor,anchor+f"""
        if self.layer_idx in {layers}:
            self.register_buffer("_marks", torch.zeros((4,1,2048), dtype=torch.bfloat16), persistent=False)
            self.register_buffer("_stamp", torch.zeros(1, dtype=torch.long), persistent=False)
            _landmarks[self.layer_idx] = self
""")
m+="\n_landmarks = {}\n"
for j,(anchor,name) in enumerate([("        if aux_taps is not None:", "block_input"),
 ("        mlp_hc = self.mlp_hyper_connection","attn_out"),
 ("        if self.use_sequence_parallel:\n            # MoE consumes","block_input"),
 ("        return hidden_states, mlp_out, injection","mlp_out")]):
    assert m.count(anchor)>=1
    code=f"        if self.layer_idx in {layers}:\n            self._marks[{j}].copy_({name}.index_select(0, torch.arange(-59,-58,device={name}.device) % {name}.shape[0]))\n"
    if j==0:
        code+="            self._stamp.copy_(positions.reshape(-1,positions.shape[-1])[0].index_select(0, torch.arange(-59,-58,device=positions.device) % positions.shape[-1]))\n"
    m=m.replace(anchor,code+anchor)
point="        if global_input_batch.has_prefill and torch.distributed.get_rank()==0:"
assert r.count(point)==1
r=r.replace(point,'''        if global_input_batch.has_prefill and global_input_batch.num_tokens in (94,151):
            from pathlib import Path as TracePath
            marker=TracePath("/ie027-trace/active")
            if marker.exists():
                import hashlib,json
                from vllm.models.qwen4_exp.amd.model import _landmarks
                rank=torch.distributed.get_rank()
                def rows(x):
                    return [hashlib.sha256(row.tobytes()).hexdigest() for row in x.view(torch.uint8).numpy()]
                data={k:dict(stamp=v._stamp.tolist(),ops=[rows(x) for x in v._marks.cpu()],extras=[rows(x) for x in v._extras.cpu()],sizes=v._sizes.tolist())
                      for k,v in _landmarks.items()}
                marker.with_name(marker.read_text().strip()+f"-{rank}.json").write_text(json.dumps(data))
''' + point)
for name,src in [("runner.py",r),("model.py",m)]:
    compile(src,name,"exec")
    Path(name).write_text(src)
anchor='        hc_config = HyperConnectionConfig('
assert m.count(anchor)>=1
m=m.replace(anchor,'''        if self.layer_idx == 27:
            self.register_buffer("_extras", torch.zeros((6,1,2048),dtype=torch.float32), persistent=False)
            self.register_buffer("_sizes", torch.zeros((6,2),dtype=torch.int32), persistent=False)
            def attach(mod, slot):
                def capture(module, args, out):
                    t = out[0] if isinstance(out,tuple) else out
                    row = t.index_select(0,torch.arange(-59,-58,device=t.device) % t.shape[0])
                    self._extras[slot,:,:t.shape[-1]].copy_(row)
                    self._sizes[slot,0].fill_(t.shape[0])
                    self._sizes[slot,1].fill_(t.shape[-1])
                if mod is not None:
                    mod.register_forward_hook(capture)
            attach(self.mlp.gate,0)
            attach(self.mlp.shared_expert_gate,1)
            attach(self.mlp.shared_expert.gate_up_proj,2)
            attach(self.mlp.shared_expert.down_proj,3)
            attach(self.mlp.shared_expert,4)
            attach(self.mlp.experts,5)
''' + anchor,1)
compile(m,"model.py","exec")
Path("model.py").write_text(m)
