"""Compare P39 vertex slices with P37 and run CPU-only smoke probes."""
import time

import numpy as np

import tm_data as t


def slice_level(row, width, index):
    """Extract one CP slice and make its compressed offsets relative."""
    points = slice(*np.searchsorted(row['u'], [index, index + 1]))
    start = index * width * len(t.LINES)
    runs = slice(*np.searchsorted(row['change'], [start, start + width * len(t.LINES)]))
    part = {key: value[points] for key, value in row.items()
            if key not in ('shared', 'counts', 'change', 'conditions', 'decisions')}
    part.update(counts=row['counts'][index:index + 1], change=row['change'][runs] - start,
                conditions=row['conditions'][runs], decisions=row['decisions'][runs])
    return part


class Witness:
    def __init__(self, prior):
        self.prior = prior
        self.matches = 0
        self.source = None
        self.row = None

    def __call__(self, tag, i, u, shared, row):
        source = t.VERTICES[tag]
        _, _, axes = self.prior
        t.require(t.same_bits(shared, axes[source]), f'P37 joint risk axis {tag} {source}')
        old_i = int(np.searchsorted(axes[t.CP], u))
        t.require(old_i < len(axes[t.CP]) and axes[t.CP][old_i] == u, f'P37 CP31 cut {u}')
        if self.source != source:
            self.row = t.prior_scan.read(self.prior, (source, 0, t.sr.WIDTH))
            self.source = source
        old = slice_level(self.row, len(shared), old_i)
        old['u'] = np.full_like(old['u'], i)
        t.require(old.keys() == row.keys(), f'P37 slice schema {tag} {source}')
        for key, data in row.items():
            t.require(t.same_bits(data, old[key]), f'P37 vertex slice {tag} {source} {u} {key}')
        self.matches += 1


def smoke(prior=None, original=None):
    from tm_run import inspect

    first = time.monotonic()
    prior = t.prior_scan.open_grid() if prior is None else prior
    original = t.parent.open_grid() if original is None else original
    indices = t.SMOKE_INDICES
    values = t.prepare(original, prior=prior, indices=indices)
    data = t.inputs({key: dict(zip(indices, x, strict=True)) for key, x in values.items()})
    for j in indices:
        key = t.RISK[j]
        guard = Witness(prior) if key in t.VERTICES else None
        start = time.monotonic()
        row, axis, calls = t.tile(data, j, guard)
        matches = guard.matches if guard is not None else 0
        t.require(matches == (t.WIDTH if key in t.VERTICES else 0), 'P39 smoke overlap')
        print('P39 smoke', key, t.DESIGN[key], inspect(row, len(axis)),
              'P37 slices', matches, 'product refreshes', calls, round(time.monotonic() - start, 2),
              flush=True)
    print('P39 smoke complete', round(time.monotonic() - first, 2), flush=True)


if __name__ == '__main__':
    t.install()
    smoke()
