"""One verified benchmark worker per handoff. Keep the original supervisor alive."""
import contextlib
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import select
import signal
import socket
import subprocess as sp
import sys
import time

from lt.locks import ROOT

D = Path.home() / 'llava_latency_benchmark'
SH = D / 'benchmark.sh'
SCRIPT_SHA = '1c2372fe000326643fea773274e527ca3c6faf1b0d95f18780f63b413f01abc7'
MEASURE = Path.home() / ('VTC-Research/topics/projects/fourier-backbone-landscape/'
                         'experiments/E002-llava-fourier-budget-sweep/measure.py')
HOLD_PY = Path.home() / 'vtc-envs/fourier-llava/env/bin/python'


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def gate():
    ops = Path(os.environ['E003_OPS'])
    latest = json.loads((ops/'latest.json').read_bytes())
    check(not (ops/'LOW').exists() and latest['remaining'] > 1 and
          0 <= time.time()-latest['ts'] < 120, 'quota low / monitor not fresh')


def event(key, **fields):
    print(json.dumps(dict(ts=time.time(), event=key, **fields)), flush=True)


def run(*cmd):
    return sp.check_output(cmd, text=True, timeout=15).strip()


def proc(pid):
    path = Path('/proc') / str(pid)
    try:
        if path.stat().st_uid != os.getuid():
            return None
        args = (path/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        st = (path/'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, args=args, ppid=int(st[1]), pgid=int(st[2]), start=st[19], state=st[0])
    except (OSError, IndexError, ValueError):
        return None


def supervisor():
    check(__debug__ and socket.gethostname() == 'gpu41' and platform.machine() == 'x86_64', 'host')
    check(SH.stat().st_uid == os.getuid() and hashlib.sha256(SH.read_bytes()).hexdigest() == SCRIPT_SHA,
          'unexpected benchmark.sh')
    job = proc(int(run('tmux', 'list-panes', '-t', '=llava_latency_benchmark', '-F', '#{pane_pid}')))
    check(job and job['args'] == ['bash', str(SH), 'run'] and job['state'] != 'T', 'supervisor')
    return job['pid']


def devices():
    out = {}
    for line in run('nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu',
                    '--format=csv,noheader,nounits').splitlines():
        g, uid, name, used, free, util = line.split(', ')
        out[int(g)] = dict(uuid=uid, name=name, used=int(used), free=int(free), util=int(util), pids=[])
    lookup = {v['uuid']: v for v in out.values()}
    for line in run('nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader').splitlines():
        uid, pid = line.split(', ')
        lookup[uid]['pids'].append(int(pid))
    return out


def pair(g, d):
    """Return only an owned, unique and running card shell + its exact measure.py child."""
    pg = D/f'gpu{g}.pgid'
    if len(d['pids']) != 1 or not pg.is_file() or (D/f'gpu{g}.giveup').exists():
        return None
    shell = proc(int(pg.read_text()))
    task = proc(d['pids'][0])
    if not (shell and task):
        return None
    pid = shell['pid']
    args = task['args']
    if not (shell['args'] == ['bash', str(SH), 'card', str(g), d['uuid']] and
            shell['pgid'] == pid == task['ppid'] == task['pgid'] and
            args[:4] == [str(HOLD_PY), '-B', '-u', str(MEASURE)] and
            len(args) == 10 and args[4] in ('vanilla', 'f144', 'f256', 'f64', 'f36') and
            args[5:7] == ['profile', '1'] and Path(args[7]).parent == D/f'gpu{g}' and
            args[8:] == ['--repeats', '500'] and shell['state'] != 'T'):
        return None
    return shell, task


def current(ident):
    live = proc(ident['pid'])
    return live and all(live[k] == ident[k] for k in ('start', 'args', 'pgid'))


@contextlib.contextmanager
def handle(ident):
    # gpu41 is x86-64 Linux 5.4. Its Python builds don't export pidfd_open.
    # Pin the process before rechecking identity, never signal a PID or whole group by name.
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(434, ident['pid'], 0)  # SYS_pidfd_open
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'pidfd_open')
    try:
        def send(sig):
            check(current(ident), 'process identity changed')
            if libc.syscall(424, fd, int(sig), 0, 0) < 0:  # SYS_pidfd_send_signal
                raise OSError(ctypes.get_errno(), 'pidfd_send_signal')
        send(0)
        yield send
    finally:
        os.close(fd)


def recover(shell, gpu, uid, fd, ready, *, simulation=False):
    """Another session, armed before SIGSTOP. Pipe EOF survives dispatcher loss."""
    with handle(shell) as resume:
        os.write(ready, b'R')
        os.close(ready)
        deadline = time.monotonic()+50
        reason = 'startup_timeout'
        try:
            while time.monotonic() < deadline:
                if select.select([fd], [], [], .25)[0] and not os.read(fd, 1):
                    reason = 'pipe_closed'
                    break
                if not simulation:
                    d = devices()[gpu]
                    check(d['uuid'] == uid, 'UUID changed')
                    if d['pids'] and all(os.getpgid(p) != shell['pgid'] for p in d['pids']):
                        reason = 'occupied'
                        break
        finally:
            resume(signal.SIGCONT)
            event('single_worker_continued', gpu=gpu, pid=shell['pid'], reason=reason)
            os.close(fd)


def arm(shell, g, uid, log, *, simulation=False):
    r, w = os.pipe()
    ready_r, ready_w = os.pipe()
    watch = sp.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '_watch',
                      json.dumps(shell), str(g), uid, str(r), str(ready_w), str(int(simulation))],
                     pass_fds=(r, ready_w), start_new_session=True, stdin=sp.DEVNULL,
                     stdout=log, stderr=sp.STDOUT)
    os.close(r)
    os.close(ready_w)
    try:
        check(select.select([ready_r], [], [], 10)[0] and os.read(ready_r, 1) == b'R', 'watchdog')
    finally:
        os.close(ready_r)
    return watch, w


def restored(g, uid, timeout=150):
    deadline = time.monotonic()+timeout
    matches = 0
    while True:
        supervisor()
        d = devices()[g]
        check(d['uuid'] == uid, 'UUID changed')
        owner = pair(g, d)
        if owner and d['used'] >= 12000:
            matches += 1
            if matches >= 2:
                event('restored', gpu=g, **d)
                return d
        else:
            matches = 0
        check(time.monotonic() < deadline, f'no verified reoccupation for GPU {g}: {d}')
        time.sleep(1)


def short_exits(lines, gpu):
    """Count consecutive short nonzero exits under the existing per-card supervisor."""
    pattern = re.compile(rf' END gpu{gpu} [^ ]+ rc=(\d+) after (\d+) s$')
    failures = 0
    for line in lines:
        match = pattern.search(line.rstrip())
        if match:
            rc, seconds = map(int,match.groups())
            failures = failures+1 if rc != 0 and seconds < 120 else 0
        elif f' WORKER gpu{gpu} started' in line:
            failures = 0
    return failures


def avoid_giveup(g, uid, task):
    """Avoid a fifth quick exit. Leave the existing benchmark serving the card while waiting."""
    with (D/'benchmark.log').open() as stream:
        count=short_exits(stream,g)
    if count < 4:
        return
    not_before = int(task['start'])/os.sysconf('SC_CLK_TCK')+122
    remaining = lambda: not_before-time.clock_gettime(time.CLOCK_BOOTTIME)
    event('guard_stability',gpu=g,consecutive=count,wait_s=max(0,remaining()))
    while remaining()>0:
        gate()
        check(current(task),'benchmark changed while waiting')
        time.sleep(max(0,min(remaining(),3)))
    supervisor()
    d = devices()[g]
    verified = pair(g,d)
    check(d['uuid']==uid and verified and verified[1]['pid']==task['pid'] and d['used']>=12000,
          'card changed before stable handoff')


def lease(g, expected_uid, cmd, path, env):
    """Run exactly one process in an independent session, then verify its replacement."""
    gate()
    with (ROOT/f'gpu-{g}.lock').open('a') as lock, (path/'guard.log').open('x') as log:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor()
        d = devices()[g]
        check(d['uuid'] == expected_uid and 'RTX 3090' in d['name'], 'target device')
        mine = pair(g, d)
        check(mine and d['used'] >= 12000, f'not a dedicated benchmark card: {g}')
        shell, task = mine
        avoid_giveup(g,d['uuid'],task)
        with handle(shell) as wake, handle(task) as terminate:
            watch, writer = arm(shell, g, d['uuid'], log)
            paused = False
            try:
                gate()
                check(watch.poll() is None, 'watchdog exited early')
                wake(signal.SIGSTOP)  # only the waiting per-card bash, never the supervisor
                paused = True
                for _ in range(100):
                    if proc(shell['pid'])['state'] == 'T':
                        break
                    time.sleep(.01)
                check(proc(shell['pid'])['state'] == 'T' and devices()[g]['pids'] == [task['pid']],
                      'card changed before handoff')
                event('handoff', gpu=g, before=d, shell=shell['pid'], monitor=watch.pid)
                terminate(signal.SIGTERM)
                end = time.monotonic()+20
                while time.monotonic() < end:
                    after = devices()[g]
                    if not after['pids'] and after['free'] >= 23500:
                        break
                    check(after['pids'] in ([], [task['pid']]), 'new device user')
                    time.sleep(.15)
                else:
                    raise RuntimeError('benchmark child did not exit')
                gate()
                check(watch.poll() is None and proc(shell['pid'])['state'] == 'T', 'reservation changed')
                check(devices()[g]['pids'] == [], 'device became busy')
                with (path/'worker.log').open('x') as out:
                    job = sp.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=d['uuid']), cwd=env['E003_SRC'],
                                   start_new_session=True, pass_fds=(writer,), stdin=sp.DEVNULL,
                                   stdout=out, stderr=sp.STDOUT)
                    event('worker', gpu=g, pid=job.pid, command=cmd)
                    os.close(writer)
                    writer = None
                    rc = job.wait()
                    event('worker_end', gpu=g, pid=job.pid, rc=rc)
            finally:
                if writer is not None:
                    os.close(writer)
                if paused and current(shell):
                    wake(signal.SIGCONT)
                watch.wait(timeout=60)
                if paused:
                    restored(g, d['uuid'])
            return rc


def selftest():
    """Use a disposable CPU process. Test orphan-proof recovery without touching any card."""
    import tempfile
    with tempfile.TemporaryFile() as log:
        dummy = sp.Popen(['sleep', '20'], start_new_session=True)
        try:
            # /proc may still show an empty cmdline during exec of the test child.
            for _ in range(100):
                ident = proc(dummy.pid)
                if ident and ident['args'] == ['sleep', '20'] and ident['pgid'] == dummy.pid:
                    break
                time.sleep(.01)
            else:
                raise RuntimeError('test child did not start')
            with handle(ident) as send:
                watch, pipe = arm(ident, -1, 'cpu', log, simulation=True)
                send(signal.SIGSTOP)
                time.sleep(.08)
                check(proc(dummy.pid)['state'] == 'T', 'test child not stopped')
                os.close(pipe)
                check(watch.wait(timeout=5) == 0 and proc(dummy.pid)['state'] != 'T', 'watchdog failed')
                log.seek(0)
                event('cpu_watchdog_pass', output=log.read().decode())
        finally:
            dummy.kill()
            dummy.wait()
    event('precheck', supervisor=supervisor(), devices={i:dict(**d, verified=bool(pair(i,d)))
                                                      for i,d in devices().items()})


if __name__ == '__main__':
    if sys.argv[1:] == ['check']:
        selftest()
    elif sys.argv[1] == '_watch':
        _, _, identity, gpu, uuid, pipe_fd, ready_fd, sim = sys.argv
        recover(json.loads(identity), int(gpu), uuid, int(pipe_fd), int(ready_fd), simulation=bool(int(sim)))
