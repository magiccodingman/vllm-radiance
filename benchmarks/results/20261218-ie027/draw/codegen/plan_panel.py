from pathlib import Path
p=Path('replay.py')
s=p.read_text()
a=s.index("    for name, indices")
b=s.index("        sem=",a)
s=s[:a]+"""    plan=[
        ('solo163',[163],1),('solo166',[166],1),
        ('pair',[162,163],2),('reverse',[163,162],2),
        ('alt',[164,163],2),('altrev',[163,164],2),
        ('rust',[165,166],2),('rust2',[164,166],2),
        ('queue',list(range(160,172)),4),
        ('held',list(range(184,192)),4),
        ('queue2',list(range(160,172)),4),
        ('repeat163',[163],1),('repeat166',[166],1)]
    for name, indices, width in plan:
        print(name,indices,flush=True)
"""+s[b:]
p.write_text(s)
p=Path('run.sh')
s=p.read_text()
cmd=next(x for x in s.splitlines() if 'replay.py' in x)
s=s.replace(cmd,cmd+'\n'+cmd.replace('replay.py','previous.py').replace('$d/receipts','$d/prior').replace('$d/panel.log','$d/prior.log'))
p.write_text(s)
