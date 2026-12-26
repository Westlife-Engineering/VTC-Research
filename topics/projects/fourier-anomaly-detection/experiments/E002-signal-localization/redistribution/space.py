"""Local sampling and stop flag. Never delete files or affect other users."""
from pathlib import Path
import os
import shutil
import time
from datetime import datetime,timezone

ROOT = Path(os.environ['E002_RUN'])
STOP = ROOT/'meta/space.stop'
SHM = Path('/dev/shm')
GIB = 1 << 30
# Reserve extra breathing room on a shared volume. Task-local scratch uses tmpfs.
RESERVE = 36 * GIB


def guard():
    if STOP.exists() or shutil.disk_usage(ROOT).free < RESERVE:
        raise RuntimeError('disk reserve reached; halt dispatch and inspect disposable scratch')


def watch():
    with (ROOT/'logs/space.tsv').open('a', buffering=1) as log:
        while not (ROOT/'meta/monitor.done').exists():
            home = shutil.disk_usage(ROOT).free
            shm = shutil.disk_usage(SHM).free
            print(datetime.now(timezone.utc).isoformat(), home, shm, sep='\t', file=log)
            if home < RESERVE:
                STOP.touch(exist_ok=True)
            time.sleep(10)


if __name__ == '__main__':
    watch()
