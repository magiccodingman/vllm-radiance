from pathlib import Path
src=Path("mlp27.orig").read_text().split("anchor='        hc_config = HyperConnectionConfig('")[1]
src="anchor='        hc_config = HyperConnectionConfig('" +src
src=src.replace('== 27','== 2').replace('6,1,2048','6,8,2048')
src=src.replace('t.index_select(0,torch.arange(-59,-58,device=t.device) % t.shape[0])','t[:8]').replace('slot,:,:t.shape','slot,:t.shape[0],:t.shape')
m=Path('model.py').read_text()
exec(src)
p=Path('peer_head.py')
s=p.read_text()
anchor='        if aux is not None:'
assert s.count(anchor)==1
s=s.replace(anchor,'''            v=_landmarks[2]
            sizes=v._sizes.tolist()
            if any(h<=index or not 1<=w<=2048 for h,w in sizes):
                raise ValueError(f"bad hook shapes {sizes}")
            record["shapes"]=sizes
            record["ops"]=[sha256(x[:w].numpy().tobytes()).hexdigest()
                           for x,(_,w) in zip(v._extras[:,index].cpu(),sizes)]
''' +anchor)
compile(s,'peer_head.py','exec')
p.write_text(s)
p=Path("unmarked.py")
s=p.read_text()
a=s.index("        ('solo',")
b=s.index('    ]:',a)
s=s[:a]+"""        ('reverse',[163,162],2),('alt',[164,163],2),
        ('alt2',[163,164],2),('reverse2',[163,162],2),
"""+s[b:]
compile(s,"peers.py","exec")
Path("peers.py").write_text(s)
p=Path('run.sh')
s=p.read_text()
a=s.index('  mkdir "$d/unmarked"')
b=s.index('  stamp "$lane-panel"',a)
block=s[a:b].replace('unmarked','peers')
s=s[:a]+s[b:]
p.write_text(s.replace('  stamp "$lane-end"','  stamp "$lane-end"\n'+block))
