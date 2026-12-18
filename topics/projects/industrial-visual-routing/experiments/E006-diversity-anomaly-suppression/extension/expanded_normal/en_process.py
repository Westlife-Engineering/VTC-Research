"""Run one explicit P16 stage transition at a time under the current controller."""
import argparse
import fcntl
import os
import time

import en_plan as plan
from common6 import digest, load, require
from en_audit import audit, verify_reuse
from en_fleet import ROOT, fleet
from wide_fleet import unresolved


def watcher():
    require(not (fleet.CONTROL / 'stop').exists()
            and time.time() - (fleet.CONTROL / 'current-heartbeat').stat().st_mtime < 20,
            'start operations/control.py watch expanded_normal')


def enqueue(phase):
    watcher()
    require(not (fleet.CONTROL / 'pause').exists() and not unresolved(fleet, ongoing=True),
            'resolve the failed or paused queue')
    jobs = plan.submit(phase)
    new = sum(fleet.enqueue(key, job) for key, job in jobs.items())
    if any((fleet.P / key).is_file() for key in jobs):
        (fleet.CONTROL / 'enabled').touch()
    print('queued', phase, len(jobs), 'new', new, flush=True)


def retry(key):
    watcher()
    failures = sorted(fleet.FAILED.glob(key + '.*'))
    require(key.endswith('.json') and failures, 'unknown failed key')
    item = load(failures[-1])
    require(item['fingerprint'] == digest(item['job']), 'changed failed assignment')
    plan.check_job(item['job'], key, plan.check())
    fleet.retry(key)
    if not unresolved(fleet, ongoing=True):
        (fleet.CONTROL / 'pause').unlink(missing_ok=True)
        (fleet.CONTROL / 'enabled').touch()


def finish():
    from en_audit import read_join

    read_join('full')
    require(not any(fleet.P.glob('*.json')) and not any(fleet.ACTIVE.glob('*.json'))
            and not unresolved(fleet), 'unfinished P16 shards')
    if (fleet.CONTROL / 'stop').exists():
        require(all('end' in v for v in fleet.past()), 'stop while workers are active')
        return
    watcher()
    enabled = fleet.CONTROL / 'enabled'
    if enabled.exists():
        enabled.rename(enabled.with_name('finished-' + str(time.time_ns())))
    deadline = time.monotonic() + 30
    while any('end' not in v for v in fleet.past()):
        watcher()
        require(time.monotonic() < deadline, 'inspect workers still releasing')
        time.sleep(.4)
    (fleet.CONTROL / 'stop').touch()
    print('P16 workers released', len(fleet.past()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('submit', 'accept', 'verify'):
        sub.add_parser(name).add_argument('phase', choices=('pilot', 'full'))
    sub.add_parser('retry').add_argument('key')
    sub.add_parser('finish')
    sub.add_parser('parents')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only producer and acceptance')
    if args.action == 'parents':
        plan.install()
        verify_reuse()
        raise SystemExit(0)
    fleet.init()
    with (ROOT / 'producer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'submit':
            enqueue(args.phase)
        elif args.action in ('accept', 'verify'):
            audit(args.phase, verify=args.action == 'verify')
        elif args.action == 'retry':
            retry(args.key)
        else:
            finish()
