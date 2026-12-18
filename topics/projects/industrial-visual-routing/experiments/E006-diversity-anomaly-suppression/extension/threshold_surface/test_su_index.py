"""Synthetic exactness and read-only checks against an accepted P34 tile."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import su_index as g


def product(values):
    n = len(values) // 2
    return g.fold.Product('fixture', np.arange(len(values)), n, values, g.fold.canonical(values),
                          np.ones(len(values) - n, np.int8), list(range(n)),
                          list(range(n, len(values))), {})


def direct(part, risk, cp, cuts, concentrations, action):
    lo, up, other = action
    cols = np.where(risk[None, :] < cuts[:, None], lo,
                    np.where(cp[None, :] >= concentrations[:, None], up, other))
    return part.values[np.arange(len(part.seq)), cols]


class SurfaceIndex(unittest.TestCase):
    def test_ties_exact_bits_and_repeated_product_ranks(self):
        values = np.array([[0., -0., -0.], [0., 2., 3.], [.5, .5, .5],
                           [1., 1., 3.], [1., 3., 3.], [1., 1., 1.]])
        risk = np.array([0., 1., 2., 2., 1., 3.])
        cp = np.array([0., 2., 2., 1., 2., 3.])
        axis = np.array([-1., -.25, 0., .25, 1., 1.75, 2., 3., np.inf])
        part = product(values)
        u, state = np.indices((len(axis), len(axis))).reshape(2, -1)
        expected = direct(part, risk, cp, axis[state], axis[u], [0, 1, 2])
        ids = g.local_codes(part, np.array([0, 1, 2]), risk, cp, axis, axis, u, state)
        actual = part.recover(part.codes()[ids]).T
        self.assertTrue(np.array_equal(actual.view(np.uint64), expected.view(np.uint64)))
        self.assertEqual(len(set(ids.tolist())), len({row.tobytes() for row in expected}))
        self.assertNotEqual(ids[0], ids[3])
        self.assertEqual(ids[0], ids[2])
        trial = g.local_codes(part, np.array([0, 2, 1]), risk, cp, axis, axis, u[::-1], state[::-1])
        expected = direct(part, risk, cp, axis[state[::-1]], axis[u[::-1]], [0, 2, 1])
        self.assertTrue(np.array_equal(part.recover(part.codes()[trial]).T.view(np.uint64),
                                       expected.view(np.uint64)))
        self.assertEqual(len(part.table), len({row.tobytes() for row in part.recover(part.codes()).T}))

    def test_random_grid(self):
        rng = np.random.default_rng(34)
        axis = np.r_[np.arange(-4., 6.), np.inf]
        for _ in range(18):
            values = rng.choice([0., -0., .25, .4], (27, 6))
            part = product(values)
            risk, cp = rng.integers(-4, 5, (2, len(values))).astype(np.float64)
            u, state = rng.integers(0, len(axis), (2, 200))
            for action in (np.array([0, 1, 2]), np.array([2, 4, 5]), np.array([3, 3, 3])):
                ids = g.local_codes(part, action, risk, cp, axis, axis, u, state)
                expected = direct(part, risk, cp, axis[state], axis[u], action)
                self.assertTrue(np.array_equal(part.recover(part.codes()[ids]).T.view(np.uint64),
                                               expected.view(np.uint64)))
            self.assertEqual(len(part.table), len({row.tobytes() for row in part.recover(part.codes()).T}))

    def test_library_owners_and_slots(self):
        keys = np.asarray([[1, 0, 1, 1, 0, 2, 2], [0, 3, 0, 0, 2, 4, 4],
                           [2, 1, 2, 1, 1, 3, 3]], dtype=np.uint32)
        for subset in (keys, keys[:1], keys[:, :0], keys[:, [1, 2, 4]]):
            owners, slots = g.reduce_columns(subset)
            ref = {}
            for i, key in enumerate(subset.T):
                ref.setdefault(tuple(key), i)
            self.assertEqual(owners.tolist(), list(ref.values()))
            self.assertTrue(np.array_equal(subset[:, owners[slots]], subset))

    def test_tile_offsets_and_order(self):
        risk = g.h.RISK[0]
        axes = {risk: np.array([0., 1., np.inf])}
        jobs = [(risk, 0, 1), (risk, 1, 2), (risk, 2, 3)]
        grid = (Path('.'), {}, axes)
        by_u = [dict(u=np.array([0, 0, 0], np.uint16), line=np.array([0, 0, 1], np.uint8),
                     state=np.array([0, 2, 0], np.uint16)),
                dict(u=np.array([], np.uint16), line=np.array([], np.uint8),
                     state=np.array([], np.uint16)),
                dict(u=np.array([2, 2], np.uint16), line=np.array([1, 3], np.uint8),
                     state=np.array([2, 0], np.uint16))]
        with patch.object(g.scan, 'read', side_effect=lambda _, job, fields: by_u[job[1]]):
            offsets, data = g.positions(grid, jobs, 5)
            self.assertEqual(offsets.tolist(), [0, 3, 3, 5])
            self.assertEqual(data['u'].tolist(), [0, 0, 0, 2, 2])
            self.assertEqual(data['line'].tolist(), [0, 0, 1, 1, 3])
            self.assertEqual(data['state'].tolist(), [0, 2, 0, 2, 0])
            self.assertEqual(g.slices(axes, jobs, offsets)[0][-1], slice(0, 5))

    def test_codebook_file_round_trip(self):
        values = np.array([[0., -0.], [.25, .5], [1., 1.], [.125, .25]])
        with TemporaryDirectory(prefix='p34-index-test-', dir=g.R / 'tmp') as folder:
            out = Path(folder)
            scratch = out / 'scratch'
            scratch.mkdir()
            files = []
            for verify in (False, True):
                part = product(values)
                ids = [part.register(row) for row in part.reps]
                proof = g.write_book(scratch, out / 'code00.npy', part, [], verify)
                decoded = g.draw.reopen(out, {'code00': proof})['code00']
                np.testing.assert_array_equal(part.recover(decoded[ids]).view(np.uint64),
                                              values.view(np.uint64))
                files.append(proof)
            self.assertEqual(*files)


def preview_grid(name):
    base = g.run_dir(g.scan.TAG)
    if (base / 'accepted.json').exists():
        return g.scan.open_grid()
    stamp = g.scan.check()
    signed = g.load(base / 'inputs.json')
    g.require(signed['stamp'] == stamp and signed['run'] == base.name and
              signed['config'] == g.hashfile(base / 'config.json') and
              signed['axes'] == g.hashfile(base / 'axes.npz') and name in signed['order'],
              'preview source scope')
    with np.load(base / 'axes.npz', allow_pickle=False) as f:
        axes = {k: f[k] for k in f.files}
    receipt = base / 'surface' / name / 'accepted.json'
    return base, dict(stamp=stamp, receipts={name: g.hashfile(receipt)}), axes


def real(name):
    g.install()
    grid = preview_grid(name)
    axes = grid[2]
    job, = (job for job in g.scan.tasks(axes) if g.scan.name(*job) == name)
    key = job[0]
    size = g.load(grid[0] / 'surface' / name / 'accepted.json')['statistics'][g.TARGET]
    g.require(size > 0, 'preview tile must contain passing positions')
    offsets, data = g.positions(grid, [job], size)
    groups = g.slices(axes, [job], offsets)
    choose = np.unique(np.linspace(0, size - 1, 256, dtype=np.int64))
    for d in g.DS:
        cal, test, _, parts, risk, cp = g.library(d, grid)
        index = np.full((len(parts), len(g.REF) + size), np.iinfo(np.uint32).max, dtype=np.uint32)
        sizes = []
        for i, part in enumerate(parts):
            probes = g.index_product(part, risk, cp, axes[g.h.CP], groups, data, index[i])
            codes = part.codes()
            g.replay(part, codes, probes)
            for line in range(len(g.ACTIONS)):
                selected = choose[data['line'][choose] == line]
                risk_index = g.h.RISK.index(key)
                expected = direct(part, risk[risk_index, part.seq], cp[part.seq],
                                  axes[key][data['state'][selected]],
                                  axes[g.h.CP][data['u'][selected]], g.ACTIONS[line])
                decoded = part.recover(codes[index[i, len(g.REF) + selected]]).T
                np.testing.assert_array_equal(decoded.view(np.uint64), expected.view(np.uint64))
            sizes.append(len(codes))
            part.table.clear()
        owners, slots = g.reduce_columns(index[:, len(g.REF):])
        np.testing.assert_array_equal(index[:, len(g.REF) + owners[slots]], index[:, len(g.REF):])
        print(d, name, len(cal.samples), len(test.samples), size, sum(sizes), len(owners), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--real', metavar='TILE')
    args = parser.parse_args()
    if args.real:
        real(args.real)
    else:
        unittest.main(argv=[__file__])
