from pathlib import Path
from hashlib import sha256
p=Path("utils.py")
s=p.read_text()
assert sha256(s.encode()).hexdigest()=="9ecd284521f94eba96da42bb836541cc9f507a3a85afcab94cc626490ea06025"
old="(width > 8 and m == 1 and k == 2048)"
assert s.count(old)==1
s=s.replace(old,"((width > 8 or width == 4) and m == 1 and k == 2048)")
compile(s,"utils.py","exec")
p.write_text(s)
p=Path("replay.py")
s=p.read_text()
a=s.index("        ('pair-json'")
s=s[:a]+"""        ('late-json',[145,147],2),('late-story',[153,154],2),
        ('late-json2',[145,147],2),('late-story2',[153,154],2),
        ('lead-json',[147,148],2),('lead-story',[154,155],2),
"""+s[a:]
a="        await asyncio.gather(*(worker(i) for i in indices))"
assert s.count(a)==1
s=s.replace(a,"""        if name.startswith(('late','lead')):
            first=asyncio.create_task(worker(indices[0]))
            await asyncio.sleep(0.5)
            assert not first.done()
            await asyncio.gather(first,worker(indices[1]))
        else:
            await asyncio.gather(*(worker(i) for i in indices))""")
compile(s,"replay.py","exec")
p.write_text(s)
