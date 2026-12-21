import hashlib, json, subprocess, sys
from pathlib import Path
root=Path(sys.argv[1])
for big in (False,True):
 for fmt in ('NVFP4','INT4','NVFP4-assistant','INT4-assistant'):
    m=json.load(open(fmt+'.json'))
    dst=root/(m['id'].split('/')[1]+'-'+m['sha'][:8])
    dst.mkdir(exist_ok=True)
    for item in m['siblings']:
        fn=item['rfilename']
        if (item['size']>5000000)!=big:continue
        p=dst/fn
        tmp=p.with_suffix(p.suffix+'.part')
        if not p.exists():
            subprocess.run(['curl','-fsSL','--retry','4','--connect-timeout','15','--speed-limit','2048','--speed-time','60','-C','-','-o',str(tmp),'https://huggingface.co/'+m['id']+'/resolve/'+m['sha']+'/'+fn],check=True)
        f=p if p.exists() else tmp
        assert f.stat().st_size==item['size'],fn
        if 'lfs' in item:
            assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==item['lfs']['sha256']
        else:
            assert hashlib.sha1(b'blob '+str(item['size']).encode()+b'\0'+f.read_bytes()).hexdigest()==item['blobId']
        if f!=p:f.rename(p)
        print(fmt,fn,flush=True)
    if big:(dst/'REVISION').write_text(m['sha']+'\n')
