"""CPU checks against the accepted P26, P17, P19 and P34 evidence."""

import unittest

import numpy as np

import fc_inputs as f


class FullCubeInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = f.inputs()

    def test_column_order_and_source_identity(self):
        self.assertEqual(tuple(self.data.products), f.DS)
        self.assertEqual(len(f.ARMS), 341)
        self.assertEqual(len(f.REF), 24)
        self.assertEqual(f.COLUMNS, f.ARMS + f.REF)
        self.assertEqual(tuple(row['arm'] for row in f.catalog()), f.COLUMNS)
        self.assertEqual(f.REF[2], 'AP192')
        self.assertEqual((len(f.HOST), len(f.SITE), len(f.COVERAGE)), (225, 56, 60))
        protocol = f.protocol()
        self.assertEqual(protocol.pop('sha256'), f.digest(protocol))
        self.assertEqual(sum('assessment' in source for source in protocol['evidence']), 6)
        for ds in f.DS:
            with self.subTest(dataset=ds):
                parts = self.data.products[ds]
                self.assertEqual([p.name for p in parts], sorted(p.name for p in parts))
                for p in parts:
                    a, b = f.cohort(ds, 'cal')[1], f.cohort(ds, 'test')[1]
                    ordered = [*(a[i] for i in p.indices[0]), *(b[i] for i in p.indices[1])]
                    self.assertEqual(p.ids, tuple(row['id'] for row in ordered))
                    self.assertEqual(p.groups, tuple(row['group_id'] for row in ordered))
                    self.assertTrue(set(p.groups[:p.n]).isdisjoint(p.groups[p.n:]))
                    self.assertEqual(p.scores.shape, (p.n + len(p.y), 365))
                    self.assertEqual(p.scores.dtype, np.float64)
                    self.assertTrue(p.scores.flags.c_contiguous)
                    self.assertFalse(p.scores.flags.writeable)
                    self.assertEqual(p.risk.shape, (len(p.scores), 3))
                    self.assertEqual(p.cp.shape, (len(p.scores),))
                    for threshold, source in zip((*p.risk.T, p.cp), f.SIGNALS, strict=True):
                        expected = np.concatenate([
                            self.data.axes[f'{source}-{phase}-{ds}'][ids]
                            for phase, ids in zip(f.PHASES, p.indices, strict=True)])
                        np.testing.assert_array_equal(threshold, expected)
                    for name in set(f.ARMS) & set(f.REF):
                        np.testing.assert_array_equal(p.scores[:, f.ENDPOINT[name]].view(np.uint64),
                                                      p.scores[:, f.CONTROL[name]].view(np.uint64))

    def test_exact_ksdd2_references(self):
        product, = self.data.products['KSDD2']
        exact = self.data.exact
        self.assertEqual(len(product.y), 1004)
        self.assertEqual(np.count_nonzero(product.y), 110)
        for merged in (False, True):
            values = tuple(exact.numerator(product.scores[product.n:, f.CONTROL[arm]], product.y,
                                           merged=merged) for arm in f.REF)
            self.assertEqual(values, exact.numerators[merged])
            np.testing.assert_allclose([value / exact.denominator for value in values],
                                       self.data.references['KSDD2']['ap'][int(merged)], atol=f.TOL, rtol=0)

    def test_p34_signed_overlap(self):
        grid = f.surface.open_grid()
        _, receipt, axes = grid
        fields = ['u', 'line', 'state', 'change', 'decisions', 'conditions']
        for ds in f.DS:
            fields.extend((ds + '_counts', ds + '_rank'))
            if ds != 'KSDD2':
                fields.append(ds + '_minimum')
        tiles_path = f.h.OUT / 'tiles.csv'
        self.assertEqual(f.hashfile(tiles_path), receipt['summary']['sha256'])
        tiles = f.csv_rows(tiles_path)
        for risk in f.RISKS:
            candidates = [row['key'] for row in tiles
                          if row['key'].startswith(risk) and int(row['spare_iso_omit'])]
            for key in (candidates[0], candidates[-1]):
                _, lo, hi = key.split('-')
                tile = f.surface.read(grid, (risk, int(lo), int(hi)), fields)
                for i in (0, len(tile['u']) // 2, len(tile['u']) - 1):
                    with self.subTest(risk=risk, tile=key, point=i):
                        self._check_p34_point(axes, risk, int(lo), tile, i)

    def _check_p34_point(self, axes, risk, start, tile, i):
        risk_idx = f.RISKS.index(risk)
        u, line, state = (int(tile[name][i]) for name in ('u', 'line', 'state'))
        c, z = axes[f.CP][u], axes[risk][state]
        endpoints = tuple(f.ENDPOINT[name] for name in f.TRIPLES[line])
        position = ((u - start) * len(f.TRIPLES) + line) * len(axes[risk]) + state
        step = np.searchsorted(tile['change'], position, side='right') - 1
        code = int(tile['decisions'][step])
        self.assertTrue(int(tile['conditions'][step]) & 128)
        universe = (1 << len(f.REF)) - 1
        readings = np.ones((3, 2, 2, len(f.REF)), dtype=bool)
        for ds in f.DS:
            items, contribution = {}, []
            for part in self.data.products[ds]:
                lo, hi, other = endpoints
                selected = np.where(part.risk[:, risk_idx] >= z, np.where(part.cp >= c, hi, other), lo)
                chosen = part.scores[np.arange(len(selected)), selected]
                matrix = np.column_stack((chosen, part.scores[:, len(f.ARMS):]))
                cal, obs = matrix[:part.n], matrix[part.n:]
                items[part.name] = (None, None, part.y, cal, obs, None, *part.indices)
                cut = np.sort(cal[:, 0])[(95 * part.n + 99) // 100 - 1]
                contribution.append(f.h.hf.scan.th.metrics(obs[:, 0][None, :], np.array([cut]), part.y)[0])
            static, _ = f.h.hf.static(ds, items, ('chosen', *f.REF))
            read = static[0]
            np.testing.assert_array_equal(read[:7], tile[ds + '_counts'][i])
            np.testing.assert_allclose(read[7:], tile[ds + '_rank'][i], atol=f.TOL, rtol=0)
            ref = self.data.references[ds]
            if ds == 'KSDD2':
                for merged in (False, True):
                    score = self.data.exact.numerator(obs[:, 0], part.y, merged=merged)
                    self.assertAlmostEqual(score / self.data.exact.denominator, read[8 + 3 * merged], 14)
                    readings[:, :, merged] &= [score > x for x in self.data.exact.numerators[merged]]
            else:
                held = f.omission_margins(np.asarray(contribution)[None], ref['omission'])
                np.testing.assert_allclose(held[0].min(0), tile[ds + '_minimum'][i], atol=f.TOL, rtol=0)
                for j, (tp, fp) in enumerate(((0, 1), (5, 6), (3, 4))):
                    readings[j] &= (read[tp] > ref['alarm'][j, 0]) & (read[fp] <= ref['alarm'][j, 1])
                for j, auc in enumerate((7, 10)):
                    readings[:, j] &= read[auc] >= ref['auc'][j] - f.TOL
        flat = readings.reshape(len(f.READINGS), len(f.REF))
        raw_bits = sum(1 << int(j) for j in np.flatnonzero(flat[0]))
        self.assertEqual(code & universe, raw_bits)
        for k, control in enumerate(([f.REF.index('AP192')], list(range(12)), list(range(24)))):
            flags = sum(1 << int(j) for j in np.flatnonzero(flat[:, control].all(axis=1)))
            self.assertEqual((code >> (24 + 12 * k)) & 4095, flags)


if __name__ == '__main__':
    unittest.main(verbosity=2)
