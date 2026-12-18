"""Private P25 queue with a signed P19 release gate."""

import fcntl
from pathlib import Path
import sys

from common6 import R, digest, run_dir
from fleet6 import elapsed_hours

DIR = Path(__file__).resolve().parent
ROOT = R / 'extension/residual_scale'
if str(DIR.parent) not in sys.path:
    sys.path.insert(0, str(DIR.parent))

from extension.spatial_coverage.wc_fleet import fleet as predecessor
from dispatch import isolate
from en_fleet import released
from wide_fleet import unresolved


fleet = isolate()
fleet.F = ROOT / 'fleet'
fleet.HERE = DIR
fleet.elapsed_hours = elapsed_hours
for name in ('P', 'DONE', 'ACTIVE', 'FAILED', 'SLOTS', 'CONTROL'):
    setattr(fleet, name, fleet.F / getattr(fleet, name).name)


def predecessor_release():
    """Bind the P19 watcher and slot closure to its nine signed phases."""
    from extension.spatial_coverage import wc_plan as prior

    stop = predecessor.CONTROL / 'stop'
    if not stop.is_file():
        return None
    try:
        with (predecessor.F / 'scheduler.lock').open('r') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (any(predecessor.P.glob('*.json')) or any(predecessor.ACTIVE.glob('*.json'))
                    or unresolved(predecessor)):
                return None
            slots = released(predecessor)
            if slots is None:
                return None
            seal = prior.read(prior.LOCK)
            protocol = prior.file_hash(prior.LOCK)
            if seal['stamp'] != digest(seal['spec']) or prior.LOCK.stat().st_mode & 0o222:
                return None
            phases = {}
            for phase, ds in prior.PHASES:
                tag = prior.tag(phase, ds)
                folder = run_dir(tag)
                marker = folder / 'accepted.json'
                receipt = prior.read(marker)
                if (receipt['run'] != folder.name or receipt['phase'] != phase
                        or receipt['dataset'] != ds or receipt['experiment'] != seal['stamp']
                        or receipt['protocol'] != protocol or receipt['order'] != prior.query_keys(phase, ds)
                        or tuple(receipt['arms']) != prior.columns(phase)
                        or receipt['images'] != len(prior.identities(phase, ds))
                        or marker.stat().st_mode & 0o222):
                    return None
                files = [('jobs.json', 'jobs_sha256'), ('index.json', 'index_sha256'),
                         ('scores.npy', 'scores_sha256')]
                if phase == 'cal':
                    files.append(('cuts.json', 'cuts_sha256'))
                if any(prior.file_hash(folder / name) != receipt[field]
                       or (folder / name).stat().st_mode & 0o222 for name, field in files):
                    return None
                if phase == 'test' and receipt['cuts_sha256'] != phases[prior.tag('cal', ds)]['cuts_sha256']:
                    return None
                phases[tag] = dict(run=folder.name, accepted=prior.file_hash(marker))
                if phase == 'cal':
                    phases[tag]['cuts_sha256'] = receipt['cuts_sha256']
            return dict(protocol=protocol, stop=prior.file_hash(stop), slots=digest(slots), phases=phases)
    except (FileNotFoundError, BlockingIOError):
        return None
