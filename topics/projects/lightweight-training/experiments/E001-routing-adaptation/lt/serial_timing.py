"""Scoped single-device handoff for the E001 timing extension on gpu41.

Never restart the all-card service. Keep every other existing worker in its own
session. Match the supervisor's explicit mask, and re-enable the measured GPU
only after its sole CUDA owner is the registered worker or the job has ended.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time

from . import dispatch as d

# The final handoff supersedes the earlier 2–7 and 2–5 deployments.
ALLOWED = (4,)
RETURN_BY = datetime.fromisoformat('2026-12-29T07:00:00+08:00').timestamp()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def mask(cards):
    require(bool(cards) and tuple(cards) == tuple(sorted(set(cards)))
            and set(cards).issubset(ALLOWED), 'invalid reservation scope')
    return ','.join(map(str, cards))


def supervisor():
    pane, pid = d.command('tmux', 'list-panes', '-t', '='+d.SESSION,
                          '-F', '#{pane_id} #{pane_pid}').split()
    pid = int(pid)
    require(d.proc(pid) == ['bash', str(d.SH), 'run'], 'unknown supervisor')
    env = (Path('/proc') / str(pid) / 'environ').read_bytes().decode().split('\0')
    gpus, = [v[5:] for v in env if v.startswith('GPUS=')]
    require(all(v == 'REPEATS=500' for v in env if v.startswith('REPEATS=')), 'unexpected reserve mode')
    return pane, pid, gpus


def pane_worker():
    pane, pid = d.command('tmux','list-panes','-t','='+d.SESSION,
                          '-F','#{pane_id} #{pane_pid}').split()
    return pane,int(pid)


def wait_pane(pane, expected):
    for _ in range(60):
        current,pid = pane_worker()
        require(current==pane,'unexpected pane')
        if d.proc(pid)==expected:
            return pid
        time.sleep(.05)
    raise RuntimeError('supervisor transition timeout')


@contextmanager
def pause_single_supervisor():
    # Never pass an empty GPU list, which the original script interprets as all cards.
    # Gate only the verified 4-only supervisor. Its worker lives in a separate session.
    pane,old,current = supervisor()
    require(current==mask(ALLOWED)=='4', 'supervisor state')
    pending = ['bash','-c','read -rt 70 || :; exec bash "$1" run','timing-standby',str(d.SH)]
    cmd = 'exec env GPUS=4 '+shlex.join(pending)
    require(supervisor()==(pane,old,current), 'supervisor changed')
    d.command('tmux','respawn-pane','-k','-c',d.RES,'-t',pane,cmd)
    try:
        pid = wait_pane(pane,pending)
        require(pid!=old and d.proc(old) is None,'old supervisor still running')
        yield
    finally:
        # Closed input or a lost launcher also returns the original supervisor after the timeout.
        current_pane,pid = pane_worker()
        require(current_pane==pane,'supervisor changed during handoff')
        if d.proc(pid)==pending:
            d.command('tmux','send-keys','-t',pane,'Enter')
        wait_pane(pane,['bash',str(d.SH),'run'])
        require(supervisor()[2]=='4','supervisor changed on return')
        d.event('scoped_reservation',allowed='4')


def check_time():
    require(time.time()+d.TIMEOUT+120 < RETURN_BY, 'insufficient time before user handoff')


def choose(states, preferred):
    for i in preferred:
        require(i in ALLOWED, 'device outside scope')
        if d.owned_card(i, states[i]):
            return i
    raise RuntimeError('no owned candidate, leave all processes alone')


def owned_group(i, device):
    require(i in ALLOWED and d.owned_card(i, device), 'not an owned reservation')
    pg = int((d.RES / f'gpu{i}.pgid').read_text())
    members = [int(p) for p, group in (line.split() for line in
               d.command('ps','-eo','pid=,pgid=').splitlines()) if int(group)==pg]
    require(set(members) == {pg, *device['pids']}, 'unexpected group member')
    require(d.owned_card(i, device), 'changed worker')
    return pg


def reservations(states, cards):
    return [i for i in cards if d.owned_card(i,states[i])]


def timing_job(cfg):
    return cfg['action']=='timing' or (
        cfg['action']=='prepare' and cfg.get('label')=='T13b' and cfg.get('suite')=='bank_build')


def preload(i, state, job):
    """CPU-only child. No work on the device until a checked one-use grant."""
    directory,cfg = job
    require(i in ALLOWED and d.owned_card(i,state) and timing_job(cfg),'unauthorized preflight')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=state['uuid'], PYTHONPATH=cfg['source_dir'], LT_TIMING_WAIT='1')
    args = [d.CODE,'-B','-u','-m','lt.worker',str(directory)]
    with (directory/'stdout.log').open('xb') as log:
        start = time.monotonic()
        p = subprocess.Popen(args,cwd=cfg['source_dir'],env=env,stdin=subprocess.PIPE,stdout=log,
                             stderr=subprocess.STDOUT,start_new_session=True)
    return p,start,directory,cfg


def grant(active, i, state, expected, ready):
    p,start,directory,cfg = active
    require(timing_job(cfg) and (directory/'cpu_ready').is_file() and i in ALLOWED
            and state['uuid']==expected and not state['pids']
            and state['mem']<500 and state['util']<=5 and p.poll() is None,'card no longer free')
    cmd = ('cd '+shlex.quote(str(d.EXP))+' && source ./env.sh && cd '+shlex.quote(cfg['source_dir'])+
           ' && LT_TIMING_WAIT=1 CUDA_VISIBLE_DEVICES='+expected+' PYTHONPATH='+
           shlex.quote(cfg['source_dir'])+' '+shlex.join(p.args))
    d.new(directory/'request.json',dict(gpu=i,state=state,at=d.stamp(),command=cmd,worker_pid=p.pid,
          stdin='begin followed by a newline after checked handoff',cpu_preflight_s=ready-start,
          config_sha256=d.digest(directory/'config.json')))
    p.stdin.write(b'begin\n')
    p.stdin.close()
    d.event('started',gpu=i,label=cfg['label'],pid=p.pid,run=directory.name)


def handoff(i, job):
    active = None
    state = d.gpus()[i]
    pg = owned_group(i, state)
    expected = state['uuid']
    try:
        active = preload(i,state,job)
        p,start,directory,_ = active
        while not (directory/'cpu_ready').is_file():
            require(p.poll() is None and time.monotonic()-start<60,'CPU standby failed')
            time.sleep(.1)
        ready = time.monotonic()
        states = d.gpus()
        require(reservations(states,ALLOWED)==list(ALLOWED) and states[i]['uuid']==expected
                and owned_group(i,states[i])==pg,
                'reservation changed during CPU preflight')
        check_time()
        with pause_single_supervisor():
            require(owned_group(i, d.gpus()[i]) == pg, 'reservation changed on handoff')
            d.disk(8 << 30)
            release = time.monotonic()
            os.killpg(pg, signal.SIGTERM)
            while time.monotonic()-release<45:
                state = d.gpus()[i]
                if not state['pids'] and state['mem']<500 and state['util']<=5 and d.proc(pg) is None:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError('could not obtain an idle card')
            grant(active,i,state,expected,ready)
            while time.monotonic()-release<60:
                require(p.poll() is None, 'worker exited before device ready')
                current = d.gpus()[i]
                if current['pids'] == [p.pid]:
                    require(current['uuid']==expected, 'device changed')
                    observation = dict(gpu=i,pid=p.pid,uuid=expected,release_to_observation_s=time.monotonic()-release)
                    d.new(directory/'handoff.json',observation)
                    d.event('exclusive_cuda',**observation)
                    break
                require(not current['pids'],'unexpected CUDA owner')
                time.sleep(.1)
            else:
                raise RuntimeError('device readiness timeout')
        reason = 'exited'
        while p.poll() is None:
            if time.monotonic()-start > d.TIMEOUT or time.time()>RETURN_BY-120:
                reason = 'deadline'
                break
            d.disk(4 << 30)
            time.sleep(1)
        status = d.end_job(i, active, reason)
        active = None
        require(status == 'passed', 'job did not complete on the selected device')
    finally:
        try:
            if active:
                d.end_job(i, active, 'cancelled')
            elif not (job[0]/'exit.json').exists():
                d.new(job[0]/'exit.json', dict(at=d.stamp(), status='incomplete',
                      reason='not dispatched', gpu_hours=0))
        finally:
            require(supervisor()[2] == mask(ALLOWED), 'unexpected restore scope')
            end = time.monotonic()+90
            while True:
                states = d.gpus()
                held = reservations(states,ALLOWED)
                if len(held) == len(ALLOWED) or time.monotonic() > end:
                    d.event('scoped_restored', held=held)
                    require(held==list(ALLOWED), 'incomplete reservation coverage')
                    break
                time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('spec', type=Path)
    parser.add_argument('--group')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--prefer', type=int, choices=ALLOWED, default=4)
    args = parser.parse_args()
    require(__debug__ and socket.gethostname()=='gpu41' and d.WORK.name=='VTC-Research-lt-e001'
            and d.command('git','branch','--show-current')=='gpu41/lightweight-training-e001', 'workspace')
    with (d.ROOT/'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def cancel(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, cancel)
        require(os.getuid()==d.SH.stat().st_uid and d.digest(d.SH)==d.SCRIPTSHA and
                supervisor()[2]==mask(ALLOWED), 'check reservation identity and scope')
        if args.group:
            from .request_protocol import resolve
            spec = resolve(args.spec, args.group)
        else:
            spec = d.read(args.spec)
        expected = 'prepare' if args.group=='T13b' else 'timing'
        require(len(spec['jobs'])==1 and spec['common']['action']==expected
                and spec['jobs'][0].get('action', expected)==expected, 'serial timing only')
        d.verify()
        d.disk(8 << 30)
        states = d.gpus()
        end = time.monotonic()+60
        while reservations(states,ALLOWED)!=list(ALLOWED) and time.monotonic()<end:
            time.sleep(1)
            states = d.gpus()
        require(reservations(states,ALLOWED)==list(ALLOWED),'unexpected ownership, no handoff')
        i = choose(states, [args.prefer] + [g for g in ALLOWED if g!=args.prefer])
        pg = owned_group(i, states[i])
        d.event('scoped_precheck', candidate=i, pid_group=pg, devices=mask(ALLOWED),
                cpu=sorted(os.sched_getaffinity(0)), file=args.spec.name, sha256=d.digest(args.spec))
        if not args.check:
            check_time()
            job, = d.materialize(spec)
            handoff(i, job)


if __name__=='__main__':
    main()
