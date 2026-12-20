import json,glob
files=glob.glob('trace/*-2921.json')
patterns={json.load(open(f))["sites"]["15"]["ids"] for f in files}
print('samples',len(files),'memberships',len(patterns))
raise SystemExit(0 if len(patterns)>1 else 1)
