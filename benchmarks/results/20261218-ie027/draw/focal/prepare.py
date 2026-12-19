from pathlib import Path
import hashlib
s=Path('original.py').read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='4e02d7eb458e25a707f814b86cc069b6c38080dad7f6274bab8bfb1e1114d3f6'
anchor='        if self.masked_token_ids is not None:'
assert s.count(anchor)==1
tap="""        from pathlib import Path as TracePath
        marker = TracePath('/ie027-trace/active')
        if marker.exists() and torch.distributed.get_rank() == 0:
            import hashlib, json
            trace = marker.read_text().strip()
            assert shard_metadata is None and len(input_batch.req_ids) == len(logits)
            def digest(t):
                return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            loc = input_batch.query_start_loc_np
            pos = input_batch.positions[input_batch.logits_indices].tolist()
            with marker.with_name(trace+'.jsonl').open('a') as file:
                for j,rid in enumerate(input_batch.req_ids):
                    top = logits[j].topk(2)
                    print(json.dumps(dict(req=hashlib.sha256(rid.encode()).hexdigest()[:20],
                        j=j, widths=[int(loc[k+1]-loc[k]) for k in range(len(pos))],
                        pos=pos[j],hidden=digest(sample_hidden_states[j]),logits=digest(logits[j]),
                        winner=int(top.indices[0]),margin=float(top.values[0]-top.values[1]))),file=file)

"""
Path('runner.py').write_text(s.replace(anchor,tap+anchor))
