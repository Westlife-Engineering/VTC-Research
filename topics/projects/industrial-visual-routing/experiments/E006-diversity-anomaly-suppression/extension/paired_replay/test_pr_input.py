import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import pr_input as pi


class ReplayTest(unittest.TestCase):
    def setUp(self):
        hd = pi.hd
        self.dataset = hd.K
        self.product = 'synthetic'
        self.cases = [
            dict(case='HP00001', low='L', high='U', signal=hd.SIGNALS[0], t=0.),
            dict(case='HP00002', low='I_12', high='U', signal=hd.SIGNALS[1], t=.5),
            dict(case='HP00003', low='U', high='L', signal=hd.SIGNALS[2], t=0.),
        ]
        self.endpoints, self.names, self.eligible = pi._columns(self.cases)
        rng = np.random.default_rng(26)
        labels = np.tile([0, 1, 2, 0], 6).astype(np.int32)
        n = len(labels)
        n_end = len(self.endpoints)
        normal = rng.integers(-4, 5, (21, n_end)).astype(float)
        normal[:, self.endpoints.index('I_12')] = np.nan
        normal[:, self.endpoints.index('U')] = normal[:, self.endpoints.index('L')] + 1.25
        centers = np.stack((normal.mean(0), np.quantile(normal, .95, axis=0)))
        self.fields = dict(
            labels=labels, normal=normal, center=centers,
            cal_index=np.arange(n), test_index=np.arange(n),
            cal_scores=rng.integers(-4, 5, (n_end, n)).astype(float),
            test_scores=rng.integers(-4, 5, (n_end, n)).astype(float),
            cal_risk=rng.integers(-1, 2, (len(hd.SIGNALS), n)).astype(float),
            test_risk=rng.integers(-1, 2, (len(hd.SIGNALS), n)).astype(float),
        )
        self.effects = hd.double_scores(self.fields, self.endpoints, self.cases)
        self.effects.update(hd.am._product_metrics(
            self.fields, self.endpoints, [self.cases[i] for i in self.eligible]))
        self.cohorts = {}
        for phase in pi.PHASES:
            self.cohorts[phase] = [
                dict(id=f'{phase}-{n-i:03}', group_id=f'{phase}-{i // 2:03}', source=self.dataset,
                     split=phase, category=self.product, revision='mock', sha256=f'{phase}-{i:03}',
                     pixel_sha=f'{phase}-{i:03}', gold=int(phase == 'test' and label > 0),
                     micro=int(phase == 'test' and label == 1))
                for i, label in enumerate(labels)
            ]

    def synthetic_archive(self, root):
        product = root / 'product'
        product.mkdir()
        meta = dict(dataset=self.dataset, product=self.product, columns=list(self.endpoints))
        for phase, samples in self.cohorts.items():
            meta[phase] = dict(order=pi.keyset(samples),
                               rows=[{k: row[k] for k in pi.hd.sc.ROLES} for row in samples])
        (product / 'order.json').write_text(json.dumps(meta))
        np.savez(product / 'inputs.npz', **self.fields)
        np.savez(product / 'effects.npz', **self.effects)
        sm = pi.hd.sm
        denom = int((self.fields['labels'] == 1).sum())
        ks_high = np.stack([
            self.fields['test_risk'][pi.hd.SIGNALS.index(r['signal'])] >= r['t'] for r in self.cases
        ])
        np.savez(
            root / 'totals.npz', eligible=self.eligible, product_dataset=np.array([2]),
            product_micro=np.array([denom]), ks_high=ks_high,
            pooled_controls=np.stack([sm.pool(self.effects['controls'], 1, denom)] * 3),
            pooled_observed=np.stack([sm.pool(self.effects['observed'], 1, denom)] * 3),
            direct=np.stack([sm.pool(self.effects['direct'], 1, denom)] * 3),
        )
        (root / 'accepted.json').write_text('{}')
        receipt = dict(totals=pi.hd.hashfile(root / 'totals.npz'))
        archive = pi.Archive(root, pi.hd.hashfile(root / 'accepted.json'), receipt)
        return archive, product, denom

    def test_build_matches_p26_and_e006(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as folder:
            archive, product, denom = self.synthetic_archive(Path(folder))
            static = pi.hd.sm.pool(pi.hd.metrics(
                self.fields['test_scores'], pi.hd.sm.cut(self.fields['cal_scores']), self.fields['labels']),
                1, denom)
            with (patch.object(pi, 'ARCHIVE', archive), patch.object(pi, 'rows', return_value=self.cases),
                  patch.object(pi, '_frontier_static', return_value=static),
                  patch.object(pi, 'PRODUCT_COUNTS', (0, 0, 1)),
                  patch.object(pi, '_product_path', return_value=product),
                  patch.object(pi, 'cohort', side_effect=lambda d, p: (None, self.cohorts[p])),
                  patch.dict(pi.hd.DEN, {self.dataset: denom})):
                names, caldata, testdata, cuts = pi.build(self.dataset)
                self.assertEqual(names, self.names)
                self.assertEqual(names[-5:], ('HP00001', 'HP00002', 'HP00003', 'BM00001', 'BM00003'))
                for phase, (samples, scores) in zip(pi.PHASES, (caldata, testdata), strict=True):
                    self.assertEqual(samples, self.cohorts[phase])
                    raw = self.fields[phase + '_scores']
                    gate = self.fields[phase + '_risk'][0] >= 0.
                    low, high = (raw[self.endpoints.index(arm)] for arm in ('L', 'U'))
                    np.testing.assert_array_equal(scores[:, names.index('HP00001')], np.where(gate, high, low))
                    np.testing.assert_array_equal(scores[:, names.index('BM00001')], low + 1.25 * gate)
                self.assertEqual(cuts, pi.calibrate(self.dataset, *caldata, arm_ids=names))
                altered = dict(self.effects)
                altered['direct_alarms'] = self.effects['direct_alarms'].copy()
                altered['direct_alarms'][0, 0, 0, 0, 0, 0, 0] += 1
                np.savez(product / 'effects.npz', **altered)
                with self.assertRaisesRegex(ValueError, 'W alarm transitions'):
                    pi.build(self.dataset)

    def test_strict_cut_excludes_score_ties(self):
        cal = np.array([[1., 1., 2., 2.]])
        test = np.array([[1., 2., 2., 2.]])
        labels = np.array([0, 0, 1, 2])
        cut = np.array([2.])
        points = pi._points(cal, test, labels, cut)
        np.testing.assert_array_equal(points[0, :3], [0, 0, 0])
        np.testing.assert_allclose(points, pi.hd.metrics(test, cut, labels))

    def test_order_and_split_binding(self):
        cal, test = (self.cohorts[phase] for phase in pi.PHASES)
        meta = dict(order=pi.keyset(cal), rows=[{k: r[k] for k in pi.hd.sc.ROLES} for r in cal])
        with self.assertRaisesRegex(ValueError, 'original row positions'):
            pi._sample_positions(self.dataset, self.product, 'cal', cal, meta, np.arange(len(cal))[::-1])
        with self.assertRaisesRegex(ValueError, 'original row order'):
            pi._sample_positions(self.dataset, self.product, 'cal', cal[::-1], meta, np.arange(len(cal)))
        for key in ('group_id', 'id'):
            contaminated = [dict(test[0], **{key: cal[0][key]}), *test[1:]]
            with self.assertRaisesRegex(ValueError, 'calibration/test isolation'):
                pi._isolated(self.dataset, (cal, contaminated))


if __name__ == '__main__':
    unittest.main()
