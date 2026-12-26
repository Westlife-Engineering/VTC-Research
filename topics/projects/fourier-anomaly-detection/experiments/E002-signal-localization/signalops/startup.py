"""Separate synchronized cold process start. No dataset, scores or model are opened."""
import json
import os
import subprocess
import sys
import time

from .provenance import ROOT, HERE, new_id, capture, sha, read, write, elapsed, t0


def child():
    # Load the same graph of Python libraries as a timer process. Run no query.
    import torch
    from .frontend import backend
    t = time.perf_counter_ns()
    info = backend()
    before_sync = time.perf_counter_ns()
    torch.cuda.synchronize()
    ready = time.perf_counter_ns()
    print(json.dumps(dict(**info, ready_ns=ready, backend_ms=(before_sync-t)/1e6,
                          backend_synced_ms=(ready-t)/1e6)), flush=True)
    # Hold the context while the parent verifies exclusive use of this device.
    assert sys.stdin.readline().strip() == 'release'


def measure():
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from .dispatch import POOL, devices, check_gpu, reserve, verify_lock
    lock = (ROOT/'dispatch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert POOL == tuple(range(1, 8))
    devs = devices()
    assert len(set(devs.values())) == 8
    verify_lock()
    protocol = read(ROOT/'stages/P0/accepted.json')['protocol']
    receipt = ROOT/'stages/P3/accepted.json'
    assert read(receipt)['status'] == 'passed' and read(receipt)['protocol'] == protocol
    label = new_id()
    session = ROOT/'logs'/label
    session.mkdir()
    clock = t0()
    worker = [sys.executable, '-B', '-u', '-m', 'signalops.startup', 'child']
    write(session/'plan.json', [{'gpu':g, 'samples':1, 'read_rgb':False} for g in POOL])
    write(session/'start.json', dict(start=clock, stage='P3', kind='startup', cmd=sys.argv,
                                     devices=devs, source=capture(label), protocol=protocol, p3=sha(receipt),
                                     plan=sha(session/'plan.json'), worker_command=worker))

    def launch(g):
        uuid = devs[g]
        check_gpu(uuid, [])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
        with (session/f'gpu{g}.log').open('x') as log:
            begin = t0()
            t = time.perf_counter_ns()
            with subprocess.Popen(worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                  env=env, cwd=HERE, text=True) as p:
                try:
                    report = json.loads(p.stdout.readline())
                    ready = time.perf_counter_ns()
                    assert report['gpu'] == uuid and p.pid == report['pid']
                    assert report['threads'] == 1 and report['fft_cache'] == 128 and not report['tf32']
                    check_gpu(uuid, [p.pid])
                    # Linux perf_counter is monotonic and shared by parent and child.
                    assert t < report['ready_ns'] <= ready
                    report['process_synced_ms'] = (report['ready_ns']-t)/1e6
                    report['parent_reply_ms'] = (ready-t)/1e6
                    assert 0 < report['backend_ms'] <= report['backend_synced_ms'] <= report['process_synced_ms']
                finally:
                    if p.poll() is None:
                        print('release', file=p.stdin, flush=True)
            assert p.returncode == 0
            rec = dict(gpu=g, uuid=uuid, cold=report, **elapsed(begin))
            write(session/f'gpu{g}.json', rec)
            return rec

    status = 'failed'
    errors = []
    try:
        reserve('stop')
        with ThreadPoolExecutor(max_workers=len(POOL)) as pool:
            jobs = [pool.submit(launch, g) for g in POOL]
            for job in jobs:
                try:
                    rec = job.result()
                    print(rec['gpu'], rec['cold']['process_synced_ms'], rec['cold']['backend_synced_ms'])
                except Exception as exc:
                    errors.append(repr(exc))
        if errors:
            raise RuntimeError(errors)
        status = 'passed'
    finally:
        reserve('start')
        write(session/'finish.json', dict(status=status, failures=errors, **elapsed(clock)))
        print(label, status, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['child']:
        child()
    elif len(sys.argv) == 1:
        measure()
    else:
        raise SystemExit('Usage: ./run.sh startup')
