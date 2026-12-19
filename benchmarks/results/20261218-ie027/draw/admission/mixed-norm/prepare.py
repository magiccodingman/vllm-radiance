from pathlib import Path
from hashlib import sha256

s = Path("original.py").read_text()
assert sha256(s.encode()).hexdigest() == "3bd52b50e6efc02bd11b7dd62306fbeb56400a423cf4fbaa49fbe1001cadc746"
i = s.index("    if (\n        _norm4_enabled and x.shape")
j = s.index("    return rmsnorm_fn(", i)
extra = s[i:j].replace("_norm4_enabled and x.shape == (8, 16, 128)",
                       "_norm4_enabled and width in (1, 4) and x.shape == (len(x), 16, 128)")
extra = extra.replace("[:4]", "[:width]").replace("[4:]", "[width:]")
extra = extra.replace('"Radiance GDN norm4 dispatch"', '"Radiance mixed norm rows=%d width=%d", len(x), width')
s = s[:j] + """    from vllm.radiance_mixed4 import active
    width = active(len(x))
""" + extra + s[j:]
compile(s, "layernorm.py", "exec")
Path("layernorm.py").write_text(s)
