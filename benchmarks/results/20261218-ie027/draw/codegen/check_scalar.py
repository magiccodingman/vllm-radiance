import ast
from pathlib import Path
s=Path('utils.py').read_text()
guard,=[n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.BoolOp) and ast.get_source_segment(s,n)=='(width > 8 or width in (1, 4)) and m == 1 and k == 2048']
expr=compile(ast.Expression(guard),'guard','eval')
for width in (0,1,2,3,4,5,8,9,57):
    for m in (1,2,8):
        for k in (1024,2048):
            assert eval(expr)==(width in (1,4,9,57) and m==1 and k==2048)
print('54 guard cases passed')
