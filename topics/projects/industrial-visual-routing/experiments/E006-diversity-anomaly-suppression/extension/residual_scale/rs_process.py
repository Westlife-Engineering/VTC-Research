"""Explicit P25 stage transitions and retry of an identical signed shard."""

import argparse
import fcntl
import os
import re
import time

from extension.residual_scale import rs_plan as plan
from extension.residual_scale.rs_accept import audit, load_index, load_scores
from extension.residual_scale.rs_fleet import ROOT, fleet, predecessor_release, unresolved
from common6 import digest, load, require


def watcher():
    heartbeat = fleet.CONTROL / 'current-heartbeat'
    require(heartbeat.is_file() and time.time() - heartbeat.stat().st_mtime < 20
            and not (fleet.CONTROL / 'stop').exists(), 'start residual_scale/rs_control.py watch')


def enqueue_job(key, job):
    # During a repeated submit, follow the watcher's forward transitions before enqueueing.
    for state in (fleet.P, fleet.ACTIVE, fleet.DONE):
        try:
            item = load(state / key)
        except FileNotFoundError:
            continue
        require(item['job'] == job and item['fingerprint'] == digest(job), 'changed P25 assignment')
        return False
    return fleet.enqueue(key, job)


def enqueue(phase, ds):
    watcher()
    require(predecessor_release() is not None, 'P19 accepted phases and release required')
    require(not (fleet.CONTROL / 'pause').exists() and not unresolved(fleet, ongoing=True),
            'resolve the paused or failed P25 queue')
    jobs = plan.submit(phase, ds)
    new = sum(enqueue_job(key, job) for key, job in jobs.items())
    if any((fleet.P / key).exists() for key in jobs):
        (fleet.CONTROL / 'enabled').touch()
    print('queued P25', phase, ds, len(jobs), 'new', new, flush=True)


def retry(key):
    watcher()
    stamp = plan.check()
    require(re.fullmatch(r'[0-9]{2}-residual-scale-[A-Za-z0-9-]+-[0-9]{4}\.json', key),
            'invalid P25 shard key')
    failures = sorted(fleet.FAILED.glob(key + '.*'))
    require(failures, 'unknown failed P25 shard')
    item = load(failures[-1])
    require(item['fingerprint'] == digest(item['job']), 'changed failed P25 assignment')
    plan.check_job(item['job'], key, stamp)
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
            and not unresolved(fleet), 'unfinished P25 jobs')
    if (fleet.CONTROL / 'stop').exists():
        require(all('end' in record for record in fleet.past()), 'active P25 workers after stop')
        return
    watcher()
    enabled = fleet.CONTROL / 'enabled'
    if enabled.exists():
        enabled.rename(enabled.with_name('finished-' + str(time.time_ns())))
    until = time.monotonic() + 40
    while any('end' not in record for record in fleet.past()):
        watcher()
        require(time.monotonic() < until, 'waiting for P25 workers to release')
        time.sleep(.5)
    (fleet.CONTROL / 'stop').touch()
    print('P25 workers released', len(fleet.past()), flush=True)


def status():
    print('P19 signed and released', predecessor_release() is not None, flush=True)
    print({p.name: len(list(p.glob('*.json*'))) for p in (fleet.P, fleet.ACTIVE, fleet.DONE, fleet.FAILED)})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('submit', 'accept', 'verify'):
        stage = sub.add_parser(name)
        stage.add_argument('phase')
        stage.add_argument('dataset')
    sub.add_parser('retry').add_argument('key')
    sub.add_parser('finish')
    sub.add_parser('status')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only P25 producer and acceptance')
    if args.action == 'status':
        status()
        return
    require(predecessor_release() is not None, 'P19 accepted phases and release required')
    fleet.init()
    stage_audit = args.action in ('accept', 'verify')
    lock_name = (plan.tag(args.phase, args.dataset) + '.lock') if stage_audit else 'producer.lock'
    with (ROOT / lock_name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage_audit:
            audit(args.phase, args.dataset, verify=args.action == 'verify')
        elif args.action == 'submit':
            enqueue(args.phase, args.dataset)
        elif args.action == 'retry':
            retry(args.key)
        else:
            finish()


if __name__ == '__main__':
    main()
