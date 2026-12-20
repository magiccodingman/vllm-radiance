from pathlib import Path
p=Path("replay.py")
s=p.read_text()
s=s[:s.index("    plan=")]+"""    plan=[]
    for i,offsets in [(142,[42,274,535,1082]),(154,[5550,5964,6360])]:
        plan += [('solo',[i],1),('joint',[i,i+1],2)]
        plan += [(f'late-{ms}',[i,i+1],2) for ms in offsets]
        plan += [('repeat',[i],1)]
"""+s[s.index('    for name, indices'):]
s=s.replace("worker(indices[1]),worker(indices[2])","worker(indices[1])")
s=s.replace("if i in (147,154)", "if i in (142,154)")
compile(s,"replay.py","exec")
p.write_text(s)
p=Path("wire_client.py")
p.write_text(p.read_text().replace("json-schema-medium","code-rust-long"))
