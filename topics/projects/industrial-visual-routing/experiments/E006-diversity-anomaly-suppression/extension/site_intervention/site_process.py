"""Explicit P17 stage transitions and identical-job recovery."""

import argparse
import fcntl
import os
import time

import site_plan as plan
from common6 import digest, load, require
from site_accept import audit, load_index, load_scores
from site_fleet import ROOT, fleet, predecessor_release, unresolved


def watcher():
    heartbeat = fleet.CONTROL / 'current-heartbeat'
    require(heartbeat.is_file() and time.time() - heartbeat.stat().st_mtime < 20
            and not (fleet.CONTROL / 'stop').exists(), 'start operations/control.py watch site_intervention')


def enqueue(phase, ds):
    watcher()
    require(predecessor_release() is not None, 'P16 signed full run and released workers required')
    require(not (fleet.CONTROL / 'pause').exists() and not unresolved(fleet, ongoing=True),
            'resolve the paused or failed queue')
    jobs = plan.submit(phase, ds)
    new = sum(fleet.enqueue(key, job) for key, job in jobs.items())
    if any((fleet.P / key).exists() for key in jobs):
        (fleet.CONTROL / 'enabled').touch()
    print('queued SITE', phase, ds, len(jobs), 'new', new, flush=True)


def retry(key):
    watcher()
    require(predecessor_release() is not None, 'P16 release evidence changed')
    failures = sorted(fleet.FAILED.glob(key + '.*'))
    require(key.endswith('.json') and failures, 'unknown failed SITE key')
    item = load(failures[-1])
    require(item['fingerprint'] == digest(item['job']), 'changed failed SITE assignment')
    plan.check_job(item['job'], key, plan.check())
    fleet.retry(key)
    if not unresolved(fleet, ongoing=True):
        (fleet.CONTROL / 'pause').unlink(missing_ok=True)
        (fleet.CONTROL / 'enabled').touch()


def finish():
    stamp = plan.check()
    for phase, ds in plan.PHASES:
        load_scores(phase, ds, stamp)
        load_index(phase, ds, stamp)
    require(not any(fleet.P.glob('*.json')) and not any(fleet.ACTIVE.glob('*.json'))
            and not unresolved(fleet), 'unfinished SITE jobs')
    if (fleet.CONTROL / 'stop').exists():
        require(all('end' in record for record in fleet.past()), 'active SITE workers after stop')
        return
    watcher()
    enabled = fleet.CONTROL / 'enabled'
    if enabled.exists():
        enabled.rename(enabled.with_name('finished-' + str(time.time_ns())))
    until = time.monotonic() + 40
    while any('end' not in record for record in fleet.past()):
        watcher()
        require(time.monotonic() < until, 'waiting for SITE workers to release')
        time.sleep(.5)
    (fleet.CONTROL / 'stop').touch()
    print('SITE workers released', len(fleet.past()), flush=True)


def status():
    print('P16 signed and released', predecessor_release() is not None, flush=True)
    print({p.name: len(list(p.glob('*.json*'))) for p in (fleet.P, fleet.ACTIVE, fleet.DONE, fleet.FAILED)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('submit', 'accept', 'verify'):
        args = sub.add_parser(name)
        args.add_argument('phase')
        args.add_argument('dataset')
    sub.add_parser('retry').add_argument('key')
    sub.add_parser('finish')
    sub.add_parser('status')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only SITE producer and acceptance')
    if args.action == 'status':
        status()
    else:
        fleet.init()
        with (ROOT / 'producer.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == 'submit':
                enqueue(args.phase, args.dataset)
            elif args.action in ('accept', 'verify'):
                audit(args.phase, args.dataset, verify=args.action == 'verify')
            elif args.action == 'retry':
                retry(args.key)
            else:
                finish()
