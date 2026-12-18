"""Exercise observed ties, exact ranks, deleted products and the signed readback."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import te_points as p


def product(scores, n, y):
    return p.ix.fold.Product('synthetic', np.arange(len(scores)), n, scores, None, y,
                             [f'cal-{i // 2}' for i in range(n)],
                             [f'test-{i // 2}' for i in range(len(y))], {})


def legacy(part, codes, dataset):
    state = tuple(rng.bit_generator.state for rng in p.draw.reset())
    return p.draw.estimates(part, codes, state, dataset == p.t.K, reps=0)['detail']


class PointTests(unittest.TestCase):
    def test_ties_and_exact_calibration(self):
        # Normal 5% budgets are integral and fractional in the two cases.
        for n_normal in (20, 21):
            rng = np.random.default_rng(33 + n_normal)
            y = np.r_[np.zeros(n_normal), [1, 1, 1, 2, 2]].astype(np.int8)
            n_cal = 20
            choices = [-.1875, -.0625, 0, .0625, .9375, 1.0625,
                       np.nextafter(1.0625, np.inf), 1.1875, 3.0]
            scores = rng.choice(choices, size=(n_cal + len(y), 5))
            scores[:n_cal, 0] = np.r_[[0.] * 18, [1.0625, 3.]]
            scores[n_cal:, 0] = np.r_[2., 1.0625, [0.] * (n_normal - 2),
                                      [1.0625, np.nextafter(1.0625, np.inf), 1.1875, 0., 3.]]
            part = product(scores, n_cal, y)
            codes = rng.integers(0, 5, (160, len(scores)), np.uint8)
            codes[0] = 0
            expected = legacy(part, codes, p.t.V)
            actual = p.ProductPoints.prepare(part).evaluate(codes)
            np.testing.assert_array_equal(actual[:, :7], expected[:, :7])
            np.testing.assert_allclose(actual, expected, rtol=0, atol=p.t.TOL)
            np.testing.assert_array_equal(actual[:, -1].view(np.uint64), expected[:, -1].view(np.uint64))
            np.testing.assert_array_equal(actual[0, :7], [2, 1, 3, 3, 2, 2, 1])
            self.assertEqual(actual[0, -1], 1.0625)
            codes[0, 0] = 5
            with self.assertRaisesRegex(ValueError, 'endpoint outside'):
                p.ProductPoints.prepare(part).evaluate(codes)

    def test_no_micro_and_blockwise_omissions(self):
        rng = np.random.default_rng(2)
        y = np.r_[np.zeros(6, np.int8), np.full(4, 2, np.int8)]
        codes = rng.integers(0, 3, (36, 50), np.uint8)
        tables = []
        for _ in range(2):
            part = product(rng.normal(size=(50, 3)), 40, y)
            table = p.ProductPoints.prepare(part).evaluate(codes)
            np.testing.assert_allclose(table, legacy(part, codes, p.t.M), rtol=0, atol=p.t.TOL)
            np.testing.assert_array_equal(table[:, [0, 3, 5, 9, 12]], 0.)
            tables.append(table)
        index = np.tile(np.arange(36), (2, 1))
        _, control = p.refs(tables, index, 1, True)
        raw = np.stack(tables)[:, 24:]
        expected = p.draw.point_summary(raw, 1)
        minima = p.draw.minimum(raw, control)
        with patch.object(p, 'VERIFY_TILE', 2):
            delta = p.verify_cell(tables, index[:, 24:], 1, control,
                                  expected[:, :7], expected[:, 7:], minima, 'synthetic')
            np.testing.assert_array_equal(delta, np.zeros(16))
            minima[7, 1] += 1
            with self.assertRaisesRegex(ValueError, r'\[6,8\) omission mismatch'):
                p.verify_cell(tables, index[:, 24:], 1, control,
                              expected[:, :7], expected[:, 7:], minima, 'synthetic')

    def test_readback_rejects_changed_table(self):
        with TemporaryDirectory(dir='/tmp') as tmp:
            folder = Path(tmp)
            table = folder / 'group-00.npy'
            np.save(table, np.ones((2, 14)))
            spec = dict(unique=[2], omission=[])
            record = dict(design=spec, max_delta=[0.] * 13, reference=[[0.] * 13] * len(p.REF),
                          files={'group-00': p.hashfile(table)})
            receipt = dict(**record, digest=p.digest(record), sealed=42.)
            (folder / 'accepted.json').write_text(json.dumps(receipt), encoding='utf-8')
            accepted, tables = p.open_points(folder, spec)
            self.assertEqual(accepted, receipt)
            self.assertFalse(tables[0].flags.writeable)
            np.save(table, np.zeros((2, 14)))
            with self.assertRaisesRegex(ValueError, 'array digest'):
                p.open_points(folder, spec)

    def test_segmented_writer_and_binary_replay(self):
        rng = np.random.default_rng(33)
        y = np.array([0, 2, 1, 0, 1], np.int8)
        scores = rng.integers(-10, 10, (23, 2)).astype(np.float64) / 32
        part = product(scores, len(scores) - len(y), y)
        codes = rng.integers(0, 2, (16, len(scores)), np.uint8)
        with TemporaryDirectory(dir='/tmp') as tmp, patch.object(p, 'TILE', 3):
            folder = Path(tmp)
            scratch = folder / 'scratch'
            scratch.mkdir()
            table = np.lib.format.open_memmap(scratch / 'group-00.npy', mode='w+',
                                              dtype=np.float64, shape=(len(codes), 14))
            p.fill(p.t.K, [part], [codes], [table], 2, False)
            hashes = p.publish(folder, scratch, [table])
            stored = p.draw.reopen(folder, hashes)['group-00']
            p.fill(p.t.K, [part], [codes], [stored], 2, True)
            self.assertEqual(p.publish(folder, scratch, [table]), hashes)


def smoke():
    """Read bounded samples from two signed cells and check native metrics on all datasets."""
    p.t.install()
    _, extracted = p.extract.check()
    parent = p.ix.tc.check()
    keys = ('H05-CP31', 'H08-CP36')
    for d in p.DS:
        indexed, _ = p.ix.read_index(d, ('offsets',))
        names = [f'code{i:02d}' for i in range(len(indexed['shapes']))]
        _, arrays = p.ix.read_index(d, ('index', 'offsets', *names))
        cal, test, _, parts, _, _ = p.ix.library(d)
        p.require(cal.sha256 == indexed['cal'] and test.sha256 == indexed['test'], 'smoke library')
        den = p.t.hf.DEN[d]
        for key in keys:
            j = p.KEYS.index(key)
            a, b = arrays['offsets'][j:j + 2]
            row = p.extract.read(key, extracted, p.fields(d))
            p.check_coordinates(key, parent, row, b - a)
            pos = np.unique(np.linspace(0, b - a - 1, 32, dtype=int))
            cols = np.r_[np.arange(len(p.REF)), len(p.REF) + a + pos]
            tables = []
            for name, part, code in zip(names, parts, arrays['index'][:, cols], strict=True):
                routes = arrays[name][code]
                got = p.ProductPoints.prepare(part).evaluate(routes)
                expected = legacy(part, routes, d)
                p.compare(got, expected, 7, d + ' smoke product ' + part.category)
                np.testing.assert_array_equal(got[:, -1].view(np.uint64), expected[:, -1].view(np.uint64))
                tables.append(got)
            ids = np.tile(np.arange(len(cols)), (len(parts), 1))
            _, controls = p.refs(tables, ids, den, d != p.t.K)
            minimum = row[d + '_min'][pos] if d != p.t.K else None
            delta = p.verify_cell(tables, ids[:, len(p.REF):], den, controls, row[d + '_counts'][pos],
                                  row[d + '_rank'][pos], minimum, f'{d} {key}')
            print('native smoke', d, key, len(pos), delta.tolist(), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--smoke', action='store_true')
    if cli.parse_args().smoke:
        smoke()
    else:
        unittest.main()
