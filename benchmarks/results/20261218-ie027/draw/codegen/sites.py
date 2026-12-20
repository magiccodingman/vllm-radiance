from pathlib import Path
src=Path("landmarks.orig").read_text().split('point="        if self.masked_token_ids')[0]
src=src.replace('original.py','runner.orig').replace('0,1,2,3,7,15,31,39','0,1,2,3,5,7,11,15,19')
src=src.replace('(4, 2048)','(4, 8, 2048)').replace('torch.zeros(1,','torch.zeros(8,')
src=src.replace('self._marks[{j}].copy_({name}[0])','self._marks[{j}, :{name}.shape[0]].copy_({name}[:8])')
src=src.replace('self._stamp.copy_(positions.reshape(-1)[:1])','self._stamp.fill_(-1)\\n            self._stamp[:positions.shape[-1]].copy_((positions if positions.ndim == 1 else positions[0])[:8])')
exec(src)
compile(m,"model.py","exec")
Path("model.py").write_text(m)
p=Path('peer_head.py')
s=p.read_text().replace('        if aux is not None:', '''        if 436 <= pos <= 443:
            from vllm.models.qwen4_exp.amd.model import _landmarks
            bounds = batch.query_start_loc_np
            check_slot(index, bounds, i, len(ids), _landmarks, pos)
            record["token_index"] = index
            record["bounds"] = list(map(int, bounds[:len(ids)+1]))
            record["sites"]={}
            for k,v in _landmarks.items():
                v._stamp[index].fill_(-1)
                data=v._marks[:,index].detach().contiguous().cpu().view(torch.uint8).numpy()
                record["sites"][k]=[sha256(x.tobytes()).hexdigest() for x in data]
        if aux is not None:''')
s += """
def check_slot(index, bounds, owner, count, sites, pos):
    if not (0 <= owner < count and len(bounds) > count and bounds[0] == 0
            and all(a <= b for a,b in zip(bounds[:count],bounds[1:count+1]))
            and 0 <= index < 8 and bounds[owner] <= index < bounds[owner+1]):
        raise ValueError("padding or wrong owner")
    if set(sites) != {0,1,2,3,5,7,11,15,19} or any(int(v._stamp[index]) != pos for v in sites.values()):
        raise ValueError("missing or stale landmark")
"""
compile(s,"peer_head.py","exec")
p.write_text(s)
p=Path("draft/compose.yml")
p.write_text(p.read_text().replace('    volumes:\n',f'    volumes:\n      - {Path.cwd()}/model.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/amd/model.py:ro\n',1))
