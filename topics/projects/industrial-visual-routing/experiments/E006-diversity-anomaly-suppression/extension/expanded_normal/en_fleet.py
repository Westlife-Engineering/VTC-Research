"""Private P16 queue. The current extension controller owns the workers."""
import json
from pathlib import Path
import sys

from common6 import R, digest, hashfile, load, require
from fleet6 import elapsed_hours

DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(DIR.parent), str(DIR.parent / 'wide')]
from dispatch import isolate

ROOT = R / 'extension/expanded_normal'


def active():
    fleet = isolate()
    fleet.F = ROOT / 'fleet'
    fleet.HERE = DIR
    for name in ('P', 'DONE', 'ACTIVE', 'FAILED', 'SLOTS', 'CONTROL'):
        setattr(fleet, name, fleet.F / getattr(fleet, name).name)
    fleet.elapsed_hours = elapsed_hours
    return fleet


fleet = active()


def released(predecessor):
    """Prove every older process closed or its exact failed assignment was replaced."""
    slots = sorted(predecessor.SLOTS.glob('g*-*'))
    if not slots or not all((slot / 'end.json').is_file() for slot in slots):
        return None
    rows = {}
    for slot in slots:
        end = slot / 'end.json'
        result = dict(end_sha256=hashfile(end), returncode=load(end)['rc'])
        if result['returncode'] != 0:
            tasks = sorted(slot.glob('job-*.json'))
            if not tasks:
                return None
            task_path = tasks[-1]
            task = load(task_path)
            key, fp = task['key'], task['fingerprint']
            attempt = Path(task['attempt'])
            failure_files = sorted(predecessor.FAILED.glob(key + '.*'))
            replacement = predecessor.DONE / key
            events = predecessor.F / 'events.jsonl'
            if not failure_files or not replacement.is_file() or not events.is_file():
                return None
            done = load(replacement)
            substitute = Path(done['attempt'])
            marker = substitute / 'done.json'
            if not marker.is_file() or not (attempt / 'task.json').is_file():
                return None
            with events.open() as fp_events:
                failure = [event for line in fp_events if (event := json.loads(line))['event'] == 'failed'
                           and event['key'] == key and event['attempt'] == attempt.name
                           and event['gpu'] == task['physical'] and event['rc'] == result['returncode']]
            if (len(failure) != 1 or task['slot'] != slot.name or load(attempt / 'task.json') != task
                or fp != digest(task['job']) or not all(load(p)['job'] == task['job'] and
                                                       load(p)['fingerprint'] == fp for p in failure_files)
                or done['job'] != task['job'] or done['fingerprint'] != fp
                or substitute == attempt or substitute.parent != attempt.parent
                or hashfile(marker) != done['sha256'] or load(marker)['fingerprint'] != fp):
                return None
            result.update(task_sha256=hashfile(task_path), failed_event=digest(failure[0]),
                          failures={p.name: hashfile(p) for p in failure_files},
                          replacement_sha256=hashfile(replacement), marker_sha256=done['sha256'])
        rows[slot.name] = result
    return rows


def wide_drain():
    from wide_fleet import fleet as predecessor, unresolved

    if (not (predecessor.CONTROL / 'stop').is_file() or any(predecessor.ACTIVE.glob('*.json'))
        or any(predecessor.P.glob('*.json')) or unresolved(predecessor)):
        return None
    return released(predecessor)


def wide_ready():
    return wide_drain() is not None


if __name__ == '__main__':
    require(sys.argv[1:] == ['status'], 'Use en_process.py for P16 and operations/control.py to watch.')
    print({p.name: len(list(p.glob('*.json*')))
           for p in (fleet.P, fleet.ACTIVE, fleet.DONE, fleet.FAILED)})
