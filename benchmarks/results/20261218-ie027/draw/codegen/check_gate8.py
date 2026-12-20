import ast
from pathlib import Path
from types import SimpleNamespace
s=Path("utils.py").read_text()
test,=[n.test for n in ast.walk(ast.parse(s)) if isinstance(n,ast.If) and "_RADIANCE_GROUP4 and use_skinny_n5to8" in ast.unparse(n.test)]
expr=compile(ast.Expression(test),"gate8","eval")
def selected(n=8,k=2048,m=1,guard=True,bias=None,enabled=True,skinny=True,contiguous=True,dtype="bf16"):
    torch=SimpleNamespace(bfloat16="bf16")
    x=SimpleNamespace(dtype=dtype,is_contiguous=lambda:contiguous)
    weight=None
    lmhead_skinny_guard_permits=lambda w,width:guard and width==4
    _RADIANCE_GROUP4=enabled
    use_skinny_n5to8=skinny
    return eval(expr)
assert selected() and selected(m=256,k=512)
for invalid in [dict(n=4),dict(n=7),dict(k=512),dict(m=2),dict(guard=False),dict(bias=1),dict(enabled=False),dict(skinny=False),dict(contiguous=False),dict(dtype="fp16")]:
    assert not selected(**invalid)
print("gate8 eligibility passed")
