"""A second private instance of the proven E006 scheduler with one pooled budget."""
from pathlib import Path
import sys
import time
import json

from common6 import DS, R, load, require, run_dir
from fleet6 import elapsed_hours

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from dispatch import ORIGINAL, preparation, fleet as main, isolate

ROOT=R/'extension/challengers'
PRIOR=R/'extension/adaptive/response-fleet'
ROOT.mkdir(exist_ok=True,parents=True)


def slots(f):
    rows=[]
    for folder in sorted((f/'slots').glob('g*-*')):
        if (folder/'start.json').is_file():
            state=load(folder/'start.json')
            if (folder/'end.json').is_file():
                state['end']=load(folder/'end.json')['end']
            rows.append(state)
    return rows


def historical(now):
    return ORIGINAL+preparation(now)+elapsed_hours(slots(PRIOR)+slots(main.F),now)


def active():
    f=isolate()
    f.F=ROOT/'fleet'
    f.HERE=DIR
    for n in ('P','DONE','ACTIVE','FAILED','SLOTS','CONTROL'):
        setattr(f,n,f.F/getattr(f,n).name)
    first=min(r['start'] for r in slots(R/'fleet'))
    def charged(records,now):
        used=historical(now)+elapsed_hours(records,now)
        if now-first>=29.95*3600 or used>=159.80:
            (f.CONTROL/'stop').touch()
            if __name__=='__main__' and sys.argv[1:]==['watch']:
                (main.CONTROL/'stop').touch(exist_ok=True)
        return used
    f.elapsed_hours=charged
    base=f.devices
    def log_devices():
        state=base()
        with (f.F/'samples.jsonl').open('a') as stream:
            print(json.dumps(dict(time=time.time(),devices=state)),file=stream)
        return state
    if __name__=='__main__' and sys.argv[1:]==['watch']:
        f.devices=log_devices
    return f


fleet=active()
DEFERRED=main.CONTROL/'deferred-for-challengers'
MAIN=main.CONTROL/'enabled'
ENABLE=fleet.CONTROL/'enabled'


def live(f):
    require(time.time()-(f.CONTROL/'heartbeat').stat().st_mtime<20 and
            not any((f.CONTROL/t).exists() for t in ('stop','pause')),'inspect scheduler '+str(f.F))


def all_assigned():
    for ds in DS:
        name='extra-test-'+ds
        if not (R/'control'/(name+'-id')).is_file():
            return False
        jobs=run_dir(name)/'jobs.json'
        if not jobs.is_file():
            return False
        plan=load(jobs)
        if not plan or any(not ((main.ACTIVE/k).is_file() or (main.DONE/k).is_file()) for k in plan):
            return False
    return not list(main.P.glob('*.json')) and not list(main.FAILED.glob('*.json*'))


def transfer(final=False):
    """Pause only dispatch. Running chunks finish before their card can be reused."""
    live(fleet)
    require(list(fleet.P.glob('*.json')) and not ENABLE.exists(),'bad handoff state')
    if final:
        require(all_assigned(),'main test still pending')
    if not (main.CONTROL/'stop').is_file():
        live(main)
        require(MAIN.exists() and not DEFERRED.exists(),'main queue already deferred')
        MAIN.rename(DEFERRED)
        sent=time.time()
        signal=sent
        beats=0
        # Avoid a pending scan or startup racing for the same physical device.
        while True:
            running=[d for d in main.SLOTS.glob('g*-*') if not (d/'end.json').exists()]
            current=(main.CONTROL/'heartbeat').stat().st_mtime
            if current>signal:
                beats+=1
                signal=current
            if beats>=2 and all((p/'loaded.json').is_file() for p in running):
                break
            if final and (main.CONTROL/'stop').exists() and not running:
                break
            require(time.time()-sent<90,'unresolved handoff')
            time.sleep(.2)
    else:
        require(final and all('end' in r for r in slots(main.F)),'unexpected main stop')
    ENABLE.touch(exist_ok=False)
    print('started challenge dispatch',time.time(),flush=True)


def release(final=False):
    """Main work can resume on each free card once no challenger remains unbound."""
    require(not list(fleet.P.glob('*.json')),'challengers pending')
    running=[d for d in fleet.SLOTS.glob('g*-*') if not (d/'end.json').exists()]
    require(all((p/'loaded.json').is_file() for p in running),'startup race')
    if ENABLE.exists():
        ENABLE.rename(fleet.CONTROL/('disabled-'+str(time.time_ns())))
    if DEFERRED.exists() and not final:
        live(main)
        require(not MAIN.exists(),'two queues enabled')
        DEFERRED.rename(MAIN)
    print('released challenge dispatch',time.time(),flush=True)


if __name__=='__main__':
    fleet.init()
    task=sys.argv[1]
    if task=='watch':
        fleet.serve()
    elif task=='retry':
        fleet.retry(sys.argv[2])
    elif task=='status':
        t=time.time()
        print('GPU h prior, challengers',historical(t),elapsed_hours(slots(fleet.F),t))
        print({p.name:len(list(p.glob('*.json*'))) for p in (fleet.P,fleet.DONE,fleet.ACTIVE,fleet.FAILED)})
    elif task=='release':
        release()
    else:
        raise ValueError(task)
