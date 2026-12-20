from pathlib import Path
from hashlib import sha256
m=Path("qsa.orig").read_text()
assert sha256(m.encode()).hexdigest()=="d035b321ae01586d999b4e65b265560bf90d0c2c019383badc69385638ead928"
a='        self.layer_name = f"{prefix}.attn"'
assert m.count(a)==1
m=m.replace(a,a+'''
        if ".layers.3." in self.layer_name:
            self.register_buffer("_marks",torch.zeros((7,16384),dtype=torch.float32),persistent=False)
            self.register_buffer("_stamp",torch.zeros(1,dtype=torch.long),persistent=False)
            _landmarks[3]=self
''')
m+="\n_landmarks={}\n"
head,m=m.split("class Qwen4ExpQSAAttention",1)
def insert(a,code):
    global m
    assert m.count("\n"+a)==1,a
    indent=" "*(len(a)-len(a.lstrip()))
    a="\n"+a
    prefix="\n"
    m=m.replace(a,prefix+indent+'if ".layers.3." in self.layer_name:\n'+''.join(indent+'    '+line+'\n' for line in code)+a[1:])
def mark(i,name):
    return f"self._marks[{i}, :{name}[0].numel()].copy_({name}[0].reshape(-1))"
insert("        encoded_layer_name = _encode_layer_name(self.layer_name)",[mark(0,"hidden_states"),mark(1,"qkv")])
insert("        impl.forward(\n            self,\n            query,",["self._stamp.copy_(positions.reshape(-1)[:1])",mark(2,"query"),mark(3,"selected")])
for n in (8,12):
    insert(" "*n+"flat_output = attn_output.view(num_tokens, -1)\n", [mark(4,"attn_output")])
    insert(" "*n+"output, _ = self.o_proj(flat_output)\n",[mark(5,"flat_output")])
    insert(" "*n+"return output\n",[mark(6,"output")])
Path("qsa.py").write_text(head+"class Qwen4ExpQSAAttention"+m)
r=Path("original.py").read_text()
assert sha256(r.encode()).hexdigest()=="4e02d7eb458e25a707f814b86cc069b6c38080dad7f6274bab8bfb1e1114d3f6"
point="        if self.masked_token_ids is not None:"
assert r.count(point)==1
r=r.replace(point,'''        from pathlib import Path as TracePath
        marker = TracePath("/ie027-trace/active")
        if marker.exists():
            import hashlib,json
            pos = int(input_batch.positions[input_batch.logits_indices[0]])
            if 115 <= pos <= 124:
                from vllm.models.qwen4_exp.amd.qsa import _landmarks
                rank = torch.distributed.get_rank()
                loc = list(map(int,input_batch.query_start_loc_np))
                def digest(x):
                    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                sites = {k: [int(v._stamp.item()), *[digest(row) for row in v._marks.cpu()]]
                         for k,v in _landmarks.items()}
                with marker.with_name(marker.read_text().strip()+f"-{rank}.jsonl").open("a") as f:
                    print(json.dumps(dict(pos=pos,loc=loc,sites=sites,hidden=digest(sample_hidden_states[0]))),file=f)
''' + point)
Path("runner.py").write_text(r)
