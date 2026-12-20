from pathlib import Path
from hashlib import sha256
r=Path("original.py").read_text()
assert sha256(r.encode()).hexdigest()=="4e02d7eb458e25a707f814b86cc069b6c38080dad7f6274bab8bfb1e1114d3f6"
point="        if self.masked_token_ids is not None:"
assert r.count(point)==1
r=r.replace(point,'''        if global_input_batch.has_prefill and torch.distributed.get_rank()==0:
            from pathlib import Path as TracePath
            marker=TracePath("/ie027-trace/active")
            if marker.exists():
                import hashlib,json
                assert shard_metadata is None and len(sample_hidden_states)==len(input_batch.req_ids)
                def digest(x):
                    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                event=dict(loc=list(map(int,input_batch.query_start_loc_np)),
                           lens=list(map(int,input_batch.prefill_len_np)),
                           pre=list(map(bool,input_batch.is_prefilling_np)),
                           positions=input_batch.positions[input_batch.logits_indices].tolist(),
                           hidden=[digest(x) for x in sample_hidden_states])
                with marker.with_name(marker.read_text().strip()+".jsonl").open("a") as f:
                    print(json.dumps(event),file=f)
''' + point)
compile(r,"runner.py","exec")
Path("runner.py").write_text(r)
