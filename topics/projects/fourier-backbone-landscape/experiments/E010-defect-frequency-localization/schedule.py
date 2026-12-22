"""gpu41 only. No signals to existing processes. Monitor and guards use CPU only during inference."""
import csv
import fcntl
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import time

ROOT = Path(os.environ['R'])
PY = os.environ['E010_PY']


def query(q):
    raw = sp.check_output(['nvidia-smi', '--query-'+q, '--format=csv,noheader,nounits'],
                          text=True, timeout=10)
    return list(csv.reader(raw.splitlines(), skipinitialspace=True))


def occupied(uuid, own=()):
    return any(u == uuid and int(pid) not in own for u, pid in query('compute-apps=gpu_uuid,pid'))


def stop():
    return any((ROOT / f).exists() for f in ('abort', 'finished'))


def log(*message):
    print(time.time(), *message, flush=True)


def guard(g):
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    if stop() or occupied(uuid):
        return
    log('guard', g, os.getpid(), uuid)
    try:
        failures = 0
        while not stop() and not occupied(uuid, [os.getpid()]):
            if not (ROOT / 'go').exists():
                time.sleep(1)
                continue
            path = ROOT / 'logs' / f'gpu{g}.{time.time_ns()}.log'
            cmd = [PY, '-u', str(ROOT / 'src/additional_run.py'), 'cuda', 'gpu'+g]
            with path.open('x') as f:
                proc = sp.Popen(cmd, stdout=f, stderr=sp.STDOUT)
                log('start', g, proc.pid, path.name, cmd)
                try:
                    while proc.poll() is None:
                        if (ROOT / 'abort').exists() or occupied(uuid, [os.getpid(), proc.pid]):
                            log('yield', g)
                            return
                        time.sleep(2)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait()
                    log('exit', g, proc.returncode)
            if proc.returncode == 0:
                break
            failures += 1
            if failures == 3:
                (ROOT / 'abort').touch()
                break
            log('recovery', g, failures)
            time.sleep(3)
    finally:
        log('released', g)


def monitor():
    lock = (ROOT / 'schedule.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert socket.gethostname() == 'gpu41'
    with (ROOT / 'cards.csv').open() as f:
        cards = {u: i for i, u, *_ in csv.reader(f, skipinitialspace=True)}
    jobs = {}
    log('monitor', os.getpid(), list(cards.values()))
    while not stop():
        try:
            busy = {row[0] for row in query('compute-apps=gpu_uuid,pid')}
            for uuid, used, util in query('gpu=uuid,memory.used,utilization.gpu'):
                if uuid not in cards or uuid in busy or int(used) >= 64 or int(util) >= 5:
                    continue
                if uuid in jobs and jobs[uuid].poll() is None:
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID')
                jobs[uuid] = sp.Popen([PY, '-u', __file__, cards[uuid]], env=env)
        except (OSError, ValueError, sp.SubprocessError) as exc:
            log('poll failed', str(exc))
        time.sleep(3)
    for j in jobs.values():
        j.wait()
    log('monitor complete')


if __name__ == '__main__':
    guard(sys.argv[1]) if len(sys.argv) == 2 else monitor()
