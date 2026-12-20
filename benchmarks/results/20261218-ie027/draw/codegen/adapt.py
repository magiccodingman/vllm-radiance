from pathlib import Path
p=Path("peer_head.py")
s=p.read_text().replace('b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57','4e02d7eb458e25a707f814b86cc069b6c38080dad7f6274bab8bfb1e1114d3f6')
s=s[:s.index('    if mode not in')]+'''    if mode not in ("scores-solo","scores-medium","scores-medium2","scores-solo2"):
        raise ValueError("unexpected trace mode")
'''+s[s.index('    import torch'):]
s=s[:s.index('    expected =')]+'''    owners = list(map(int, batch.prefill_len_np[:len(ids)]))
    if len(set(owners)) != len(owners) or not set(owners).issubset({79,111}):
        raise ValueError("unexpected prompt lengths")
    if 79 not in owners:
        return
    i = owners.index(79)
    if int(batch.seq_lens_cpu_upper_bound[i]) < 434:
        return
'''+s[s.index('    lo, hi ='):]
s=s.replace('if not 10 <= pos <= (26 if FLIP else 12):','if not (434 <= pos <= 447 or 481 <= pos <= 485):')
s=s.replace('if FLIP and pos == 26:', 'if pos == 484:').replace('(4752, 803)','(11, 1892)')
s=s.replace('install(Path(sys.argv[1]))','install(Path(sys.argv[1]), taps=True)')
p.write_text(s)
p=Path("replay.py")
s=p.read_text().replace('        await asyncio.gather(*(worker(i) for i in indices))','''        marker=Path("trace/enabled")
        if client.measure:
            marker.write_text(name)
        try:
            await asyncio.gather(*(worker(i) for i in indices))
        finally:
            marker.unlink(missing_ok=True)''')
p.write_text(s)
p=Path('draft/compose.yml')
s=p.read_text()
base='/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu'
lines=[f'      - {Path.cwd()}/{name}:{base}/{name}:ro' for name in ('model_runner.py','peer_head.py')]
lines.append(f'      - {Path.cwd()}/trace:/ie027-trace:rw')
p.write_text(s.replace('    volumes:\n','    volumes:\n'+'\n'.join(lines)+'\n',1))
