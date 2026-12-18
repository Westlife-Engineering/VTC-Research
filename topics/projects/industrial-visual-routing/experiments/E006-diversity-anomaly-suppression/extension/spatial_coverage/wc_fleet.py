"""Private P19 queue controlled by the current E006 operations watcher."""

import fcntl
from pathlib import Path
import sys

from common6 import R, digest, hashfile, load, run_dir
from fleet6 import elapsed_hours

DIR = Path(__file__).resolve().parent
ROOT = R / 'extension/spatial_coverage'
for folder in (DIR.parent, DIR.parent / 'site_intervention'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from dispatch import isolate
from site_fleet import fleet as predecessor
from en_fleet import released
from wide_fleet import unresolved


fleet = isolate()
fleet.F = ROOT / 'fleet'
fleet.HERE = DIR
fleet.elapsed_hours = elapsed_hours
for name in ('P', 'DONE', 'ACTIVE', 'FAILED', 'SLOTS', 'CONTROL'):
    setattr(fleet, name, fleet.F / getattr(fleet, name).name)


def predecessor_release():
    """Bind nine signed P17 phases and the release of every P17 worker and its watcher."""
    import site_plan

    stop = predecessor.CONTROL / 'stop'
    if (not stop.is_file() or any(predecessor.P.glob('*.json'))
            or any(predecessor.ACTIVE.glob('*.json')) or unresolved(predecessor)):
        return None
    try:
        with (predecessor.F / 'scheduler.lock').open('r') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            slots = released(predecessor)
            if slots is None:
                return None
            seal = load(site_plan.LOCK)
            if seal['stamp'] != digest(seal['spec']):
                return None
            phases = {}
            for phase, ds in site_plan.PHASES:
                tag = site_plan.tag(phase, ds)
                if not (R / 'control' / (tag + '-id')).is_file():
                    return None
                folder = run_dir(tag)
                path = folder / 'accepted.json'
                if not path.is_file():
                    return None
                receipt = load(path)
                columns = site_plan.ARMS if phase == 'normal' else site_plan.SCORED
                if (receipt['run'] != folder.name or receipt['phase'] != phase
                        or receipt['dataset'] != ds or receipt['experiment'] != seal['stamp']
                        or tuple(receipt['arms']) != columns
                        or receipt['images'] != len(site_plan.identities(phase, ds))
                        or path.stat().st_mode & 0o222):
                    return None
                phases[tag] = dict(run=folder.name, accepted=hashfile(path))
            return dict(protocol=hashfile(site_plan.LOCK), stop=hashfile(stop),
                        slots=digest(slots), phases=phases)
    except (FileNotFoundError, BlockingIOError):
        return None
