"""P34 overlap and execution tests for the enlarged image risk range."""
from functools import lru_cache
import time
import numpy as np
import sr_data as t
from sr_data import h, parent, require


class Witness:
    def __init__(self, old):
        self.old = old
        self.matches = 0

    @lru_cache(maxsize=1)
    def part(self, tag, a):
        return parent.read(self.old, (tag, a, min(a+h.BATCH, len(self.old[2][h.CP]))))

    def __call__(self, tag, i, u, shared, row):
        require(np.array_equal(shared, self.old[2][tag]), 'old z axis')
        k = int(np.searchsorted(self.old[2][h.CP], u))
        a = k // h.BATCH * h.BATCH
        prior = self.part(tag, a)
        start = (k-a) * len(shared) * len(h.LINES)
        p, q = np.searchsorted(prior['change'], [start,start+len(shared)*len(h.LINES)])
        cells = np.flatnonzero(prior['u'] == k)
        for key, x in row.items():
            if key == 'counts':
                y = prior[key][k-a:k-a+1]
            elif key == 'change':
                y = prior[key][p:q] - start
            elif key in ('conditions','decisions'):
                y = prior[key][p:q]
            elif key == 'u':
                y = np.full(len(cells), i)
            else:
                y = prior[key][cells]
            require(np.array_equal(x, y) if x.dtype.kind != 'f' else np.allclose(x, y, rtol=0., atol=h.g.TOL),
                    'surface intersection ' + tag + ' ' + str(u) + ' ' + key)
        self.matches += 1


def smoke():
    first = time.monotonic()
    grid = parent.open_grid()
    blocks = t.prepare(grid)
    profile = t.profile(blocks)
    print('signals', len(t.RISK), len(t.GAIN), sum(v['shared'] for v in profile),
          sum(v['shared'] for v in profile)*t.WIDTH*len(h.LINES), 'distinct', len(set(v['first']for v in profile)),
          time.monotonic()-first, flush=True)
    data = t.inputs(blocks)
    for key in (*h.RISK, 'MS0739', t.NAMES[0], t.NAMES[-1]):
        guard = Witness(grid) if key in h.RISK else None
        start = time.monotonic()
        row, axis, calls = t.tile(data,t.RISK.index(key), guard)
        require(guard is None or guard.matches == t.WIDTH, 'P34 matches')
        print('tile',key,len(axis),len(row['line']),len(row['change']),calls,round(time.monotonic()-start,2),flush=True)


if __name__ == '__main__':
    t.install()
    smoke()
