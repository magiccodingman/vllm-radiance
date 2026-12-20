from pathlib import Path
p=Path("replay.py")
s=p.read_text()
s=s[:s.index("    plan=")]+"""    plan=[
        ('solo-json',[147],1),('solo-story',[154],1),
        ('pair-json',[145,147],2),('pair-story',[153,154],2),
        ('wave-json',list(range(144,150)),2),
        ('wave-story',list(range(152,156)),2),
        ('reverse-json',[147,145],2),('reverse-story',[154,153],2),
        ('repeat-json',[147],1),('repeat-story',[154],1)]
"""+s[s.index("    for name, indices"):]
s=s.replace('if i==163:', 'if i in (147,154):')
p.write_text(s)
p=Path('wire_client.py')
s=p.read_text()
assert s.count("prompt_id == 'code-gen-medium'")==2
s=s.replace("prompt_id == 'code-gen-medium'", "prompt_id in ('json-schema-medium','prose-story-long')")
p.write_text(s)
