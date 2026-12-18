"""Private P17 queue, driven by the existing operations controller."""

from pathlib import Path
import sys

from common6 import R, digest, hashfile, load, require, run_dir
from fleet6 import elapsed_hours

DIR = Path(__file__).resolve().parent
ROOT = R / 'extension/site_intervention'
P16 = 'expanded-normal-full'
P16_LOCK = R / 'extension/expanded_normal/protocol.json'
for folder in (DIR.parent, *(DIR.parent / name for name in ('expanded_normal', 'wide'))):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from dispatch import isolate
from en_fleet import fleet as predecessor, released
from wide_fleet import unresolved


fleet = isolate()
fleet.F = ROOT / 'fleet'
fleet.HERE = DIR
fleet.elapsed_hours = elapsed_hours
for name in ('P', 'DONE', 'ACTIVE', 'FAILED', 'SLOTS', 'CONTROL'):
    setattr(fleet, name, fleet.F / getattr(fleet, name).name)


def predecessor_release():
    """Bind the immutable P16 full receipt and each successfully drained worker."""
    if (not (R / 'control' / (P16 + '-id')).is_file()
            or not (predecessor.CONTROL / 'stop').is_file()
            or any(predecessor.P.glob('*.json')) or any(predecessor.ACTIVE.glob('*.json'))
            or unresolved(predecessor)):
        return None
    folder = run_dir(P16)
    mark = folder / 'accepted.json'
    drain = released(predecessor)
    if not mark.is_file() or drain is None:
        return None
    receipt = load(mark)
    seal = load(P16_LOCK)
    require(receipt['experiment'] == seal['stamp'] == digest(seal['spec'])
            and receipt['run'] == folder.name and receipt['phase'] == 'full'
            and receipt['images'] == 876 and receipt['arm_count'] == 225
            and receipt['order'] == seal['spec']['rows']
            and all(hashfile(folder / path) == receipt[k] for path, k in (
                ('index.json', 'index_sha256'), ('scores.npy', 'scores_sha256'),
                ('jobs.json', 'jobs_sha256'))), 'incomplete P16 full evidence')
    return dict(accepted=hashfile(mark), protocol=hashfile(P16_LOCK),
                stop=hashfile(predecessor.CONTROL / 'stop'), slots=digest(drain))
