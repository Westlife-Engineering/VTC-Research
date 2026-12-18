"""Smoke before the rest of the development set. End with all workers released."""
import fcntl
import time

from common6 import R, require
import wide_plan as w
from wide_accept import accept
from wide_fleet import unresolved
from stages import ready


def healthy():
    c=w.fleet.CONTROL
    require(time.time()-(c/'heartbeat').stat().st_mtime<30 and not (c/'stop').exists()
         and not (c/'pause').exists() and w.ready(),'inspect optional scheduler')


def release():
    flag=w.fleet.CONTROL/'enabled'
    if flag.is_file():
        flag.rename(flag.with_name('released-'+str(time.time_ns())))
    while any('end' not in v for v in w.fleet.past()):
        healthy()
        time.sleep(.5)
    (w.fleet.CONTROL/'stop').touch()


def run():
    w.fleet.init()
    lock=(w.ROOT/'producer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy()
    base=w.install()
    stamp=w.check()
    parents=w.validate_parents()
    if not (R/'control'/'wide-smoke-id').exists():
        require(w.empty() and not w.fleet.past(),'resolve old queue first')
    print('planned',len(w.specification()),'settings',w.estimate(),'estimated GPU seconds',flush=True)
    enable=w.fleet.CONTROL/'enabled'
    for phase in ('smoke','dev'):
        if ready(w.tag(phase)):
            continue
        jobs=w.submit(phase,stamp,parents)
        healthy()
        if not enable.exists():
            enable.touch(exist_ok=False)
        while not all((w.fleet.DONE/k).exists() for k in jobs):
            healthy()
            if unresolved(w.fleet,ongoing=True):
                raise RuntimeError('inspect failed jobs')
            time.sleep(.35)
        if phase=='dev':
            release()
        accept(phase,stamp,base)
    if not (w.fleet.CONTROL/'stop').exists():
        release()
    require(w.empty() and ready('wide-dev') and ready('wide-smoke'),'unfinished wide work')
    print('finished',stamp,w.fleet.elapsed_hours(w.fleet.past(),time.time()),time.time(),flush=True)


if __name__=='__main__':
    run()
