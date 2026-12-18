"""Read only. Count complete extension images, accepted receipts and cumulative GPU-hours."""
from datetime import datetime
from pathlib import Path
import time
from common6 import R, load
from dispatch import fleet, RUN, ORIGINAL, preparation, elapsed_hours

for name in ('replay','support'):
    root=RUN/name
    count=len(list(root.glob('*/[0-9]*.json'))) if name=='replay' else len(list(root.glob('*/*-*.json')))
    print(name,count,'end codes',[load(f)['code'] for f in sorted(root.glob('*/end.json'))])
now=time.time()
print(datetime.now().astimezone().isoformat(), 'hours', ORIGINAL, preparation(now),elapsed_hours(fleet.past(),now))
print('pause', (fleet.CONTROL/'pause').exists(), 'stop',(fleet.CONTROL/'stop').exists(),
      'heartbeat_ago', round(now-(fleet.CONTROL/'heartbeat').stat().st_mtime,1)
      if (fleet.CONTROL/'heartbeat').exists() else None)
for file in sorted((R/'control').glob('extra-*-id')):
    folder=R/'runs'/file.read_text().strip()
    if not (folder/'jobs.json').is_file():
        continue
    jobs=load(folder/'jobs.json')
    done=sum((fleet.DONE/k).exists() for k in jobs)
    count=sum(j['stop']-j['start'] for k,j in jobs.items() if (fleet.DONE/k).exists())
    active=[k for k in jobs if (fleet.ACTIVE/k).exists()]
    partial=sum(len(list((folder/'jobs'/k[:-5]).glob('attempt-*/*.ok'))) for k in active)
    print(file.stem,done,'/',len(jobs),'images',count,'+',partial,'active',len(active),
          'accepted',(folder/'accepted.json').exists())
for p in sorted(fleet.SLOTS.glob('g*-*')):
    if not (p/'end.json').exists():
        job=sorted(p.glob('job-*.json'))[-1]
        t=load(job)
        f=Path(t['attempt'])
        print(p.name, t['key'],len(list(f.glob('*.ok'))),'/',t['job']['stop']-t['job']['start'],
              'last_write',round(now-f.stat().st_mtime,1))
print('aborted attempts',len(list(fleet.FAILED.glob('*.json.*'))))
