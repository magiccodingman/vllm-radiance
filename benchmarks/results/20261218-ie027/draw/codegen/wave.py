from pathlib import Path
p=Path("replay.py")
s=p.read_text()
s=s[:s.index("    plan=")]+"""    plan=[('wave',list(range(136,160)),2),
          ('late-850',[153,154,155],2),
          ('late-1046',[153,154,155],2),
          ('late-1200',[153,154,155],2),
          ('late-1046b',[153,154,155],2)]
"""+s[s.index('    for name, indices'):]
s=s.replace("await asyncio.sleep(0.5)","await asyncio.sleep(int(name.split('-')[1].rstrip('b'))/1000)")
s=s.replace("await asyncio.gather(first,worker(indices[1]))","await asyncio.gather(first,worker(indices[1]),worker(indices[2]))")
compile(s,"replay.py","exec")
p.write_text(s)
