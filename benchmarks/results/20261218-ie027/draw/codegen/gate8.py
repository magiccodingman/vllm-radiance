from pathlib import Path
from hashlib import sha256
p=Path("utils.py")
s=p.read_text()
assert sha256(s.encode()).hexdigest()=="f59f4a05ce18d3697b397c2fe295530d3e14c107fbbe5da8c4793cff9de597ae"
old="and x.is_contiguous() and m > 8\n        and lmhead_skinny_guard_permits(weight, 4)"
assert s.count(old)==1
s=s.replace(old,old.replace("m > 8","(m > 8 or (m == 1 and k == 2048))"))
compile(s,"utils.py","exec")
p.write_text(s)
