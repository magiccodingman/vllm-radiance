import json, os, sys, time
from pathlib import Path

cg = Path(sys.argv[1])
devices = [Path('/sys/bus/pci/devices/0000:'+bus+':00.0') for bus in ('03','06')]
freq = [next(d.glob('hwmon/*/freq1_input')) for d in devices]
for _ in range(415):
    if Path('client-done').exists() or not cg.exists():
        break
    workers = []
    for pid in (cg/'cgroup.procs').read_text().split():
        try:
            p = Path('/proc')/pid
            stat = (p/'stat').read_text().rsplit(')',1)[1].split()
            workers.append([(p/'comm').read_text().strip(), sorted(os.sched_getaffinity(int(pid))), int(stat[36]), int(stat[11])+int(stat[12])])
        except (ProcessLookupError,FileNotFoundError):
            continue
    print(json.dumps(dict(t=time.monotonic(),workers=workers,
          cpu=dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines()),
          clocks=[int(f.read_text()) for f in freq],
          busy=[int((d/'gpu_busy_percent').read_text()) for d in devices])),flush=True)
    time.sleep(1)
