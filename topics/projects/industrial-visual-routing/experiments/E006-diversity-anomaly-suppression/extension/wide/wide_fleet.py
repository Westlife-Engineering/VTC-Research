"""The wide sweep queue, upstream gates, and cumulative GPU-hours accounting."""
from pathlib import Path
import sys
import time

from common6 import DS, R, digest, hashfile, load, require, run_dir
from fleet6 import elapsed_hours

DIR=Path(__file__).resolve().parent
ROOT=R/'extension/wide'
sys.path.insert(0,str(DIR.parent/'challengers'))
import challenger_fleet as prev
from dispatch import isolate

main=prev.main
challenge=prev.fleet
SOURCES=tuple(p+'-test-'+ds for p in ('extra','challenge') for ds in DS)


def charged(now):
    return prev.historical(now)+elapsed_hours(prev.slots(challenge.F),now)


def unresolved(f,ongoing=False):
    """Preserve failed attempts. Only an identical replacement can clear a block."""
    for event in sorted(f.FAILED.glob('*.json.*')):
        key=event.name.rsplit('.',1)[0]
        failed=load(event)
        fp=digest(failed['job'])
        require(failed['fingerprint']==fp and key.endswith('.json'),'invalid failure receipt')
        resolved=False
        candidates=(f.P,f.ACTIVE,f.DONE) if ongoing else (f.DONE,)
        for folder in candidates:
            try:
                rec=load(folder/key)
            except FileNotFoundError:
                continue
            require(rec['job']==failed['job'] and rec['fingerprint']==fp,'changed replacement')
            if folder==f.DONE:
                path=Path(rec['attempt'])/'done.json'
                require(rec['sha256']==hashfile(path) and load(path)['fingerprint']==fp,
                        'replacement not signed')
            resolved=True
            break
        if not resolved:
            return True
    return False


def ready():
    """Never take a slot away from a required evaluation or charge a partial result as a complete one."""
    for f in (main,challenge):
        if (not (f.CONTROL/'stop').is_file() or any('end' not in v for v in prev.slots(f.F)) or
            list(f.ACTIVE.glob('*.json')) or list(f.P.glob('*.json')) or unresolved(f)):
            return False
    for t in SOURCES:
        if not (R/'control'/(t+'-id')).is_file() or not (run_dir(t)/'accepted.json').is_file():
            return False
    return True


def active():
    f=isolate()
    f.F=ROOT/'fleet'
    f.HERE=DIR
    for n in ('P','DONE','ACTIVE','FAILED','SLOTS','CONTROL'):
        setattr(f,n,f.F/getattr(f,n).name)
    f.elapsed_hours=lambda records,now: charged(now)+elapsed_hours(records,now)
    return f


fleet=active()


if __name__=='__main__':
    if sys.argv[1:]==['watch']:
        raise SystemExit('From extension/, run: "$PY" -B operations/control.py watch wide')
    if len(sys.argv)==3 and sys.argv[1]=='retry':
        fleet.init()
        fleet.retry(sys.argv[2])
    elif sys.argv[1:] in ([],['status']):
        now=time.time()
        print('ready',ready(),'spent GPU hours',fleet.elapsed_hours(fleet.past(),now))
    else:
        raise SystemExit('Usage: wide_fleet.py [status | retry KEY | watch]')
