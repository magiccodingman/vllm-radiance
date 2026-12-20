from pathlib import Path
from hashlib import sha256
p=Path('utils.py')
s=p.read_text()
assert sha256(s.encode()).hexdigest()=='dec40f32b87d7ddb3f5b07bb160355d905640e50b607f8a1fa31424e7c302505'
anchor='(width > 8 or width == 4)'
assert s.count(anchor)==1
s=s.replace(anchor,'(width > 8 or width in (1, 4))')
compile(s,'utils.py','exec')
p.write_text(s)
p=Path("replay.py")
s=p.read_text()
s=s[:s.index("    plan=")]+"""    plan=[]
    for idx in (142,154):
        plan += [('solo',[idx],1),('late-500',[idx-1,idx],2),
                 ('late-500',[idx+1,idx],2),('late-850',[idx-1,idx],2),
                 ('late-500',[idx,idx+1],2),('repeat',[idx],1)]
"""+s[s.index('    for name, indices'):]
compile(s,'replay.py','exec')
p.write_text(s)
