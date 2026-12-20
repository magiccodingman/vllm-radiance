from pathlib import Path
from hashlib import sha256
s=Path("utils.orig").read_text()
assert sha256(s.encode()).hexdigest()=="715fb41770e44debb70523a8f9aec6d7a4cc5ba53169828a796def13aa8f1ce8"
a="        and k % 32 == 0 and m > 8 and bias is None"
assert s.count(a)==1
s=s.replace(a,"        and k % 32 == 0 and (m > 8 or (width > 8 and m == 1 and k == 2048)) and bias is None")
a='        logger.info_once("Radiance mixed4 linear rows=%d width=%d", n, width)'
assert s.count(a)==1
s=s.replace(a,'''        if m == 1:
            logger.info_once("IE027 joint gate rows=%d width=%d", n, width)
''' + a)
compile(s,"utils.py","exec")
Path("utils.py").write_text(s)
