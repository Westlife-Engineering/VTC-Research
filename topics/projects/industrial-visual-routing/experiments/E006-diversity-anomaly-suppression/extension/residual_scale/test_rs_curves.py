"""Synthetic CPU checks for P25 curve evidence, rendering and verification."""

from contextlib import redirect_stdout
import csv
from hashlib import sha256
import io
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from extension.gpu_reports import export_assess as exports
from extension.residual_scale import rs_curves as rs


def fixture(ds):
    arms = (rs.AP, *rs.ENDPOINTS, *(f'prior_{i}' for i in range(302 - 1 - len(rs.ENDPOINTS))))
    micro, positive = (14, 54) if ds == 'KSDD2' else (91, 268)
    normal = rs.IMAGES[ds] - positive
    n_by_metric = dict(micro_tp=micro, fp=normal, tp=positive, high_texture_fp=normal // 2)
    rows = {}
    for i, a in enumerate(arms):
        spec = rs.SPECS.get(a, {})
        role = 'p25_new' if a in rs.INVENTORY['arms'] else 'p25_witness' if spec else 'prior'
        micro_tp, fp = i % (micro + 1), (i * 5) % 76
        rows[a] = dict(dataset=ds, category='ALL', arm=a, normal=normal, positive=positive, micro=micro,
                       role=role, **{k: spec.get(k, '') for k in ('lam', 'b', 'c')},
                       micro_tp=float(micro_tp), fp=float(fp), tp=float(micro_tp + 12),
                       auroc=.85 + (i * 3 % 15) / 500, ap=.63 + (i * 11 % 27) / 300,
                       micro_at_05=micro_tp / micro, high_texture_fp=fp // 2)
    paired, transfers = [], []
    for group, edges in rs.FAMILIES.items():
        for a, b in edges:
            scope = dict(dataset=ds, group=group, arm=a, reference=b)
            lhs, rhs = rows[a], rows[b]
            for m in rs.METRICS:
                point = lhs[m] - rhs[m]
                paired.append(dict(scope, metric=m, delta=point, family=len(edges), radius=.09,
                                   low=point - .03, high=point + .06, valid=2000,
                                   joint_low=point - .09, joint_high=point + .09, joint_valid=2000,
                                   score_identical=0, distinct_score_pair=1))
            transfer = dict(scope, category='ALL', images=normal + positive,
                            score_changed=abs(arms.index(a) - arms.index(b)) * 4)
            for m, n in n_by_metric.items():
                left, right = int(lhs[m]), int(rhs[m])
                both = min(left, right)
                transfer.update({f'{m}_{k}': value for k, value in
                                 zip(('n', *rs.TRANSITIONS),
                                     (n, left - both, right - both, both, n - max(left, right)), strict=True)})
            transfers.append(transfer)
    return {'quality': list(rows.values()), 'paired': paired, 'transfers': transfers}


def exported_fixture(root, ds):
    report = root / f'rs-synthetic-{ds}' / 'report'
    report.mkdir(parents=True)
    files = {}
    for name, rows in fixture(ds).items():
        path = report / f'{name}.csv'
        raw = rs.csv_bytes(rows)
        path.write_bytes(raw)
        path.chmod(0o400)
        files[name] = dict(rows=len(rows), bytes=len(raw), sha256=sha256(raw).hexdigest())
    outputs = exports._prepare(rs.STAGE, report, files, 'f' * 64)
    exports._publish(root / 'evaluation' / ds, outputs)


class CurvesTest(unittest.TestCase):
    def test_inventory_and_axis(self):
        self.assertEqual(len(rs.PATHS), 5)
        self.assertTrue(all(len(path) == 18 and path[0] == 'RS000' for path in rs.PATHS.values()))
        self.assertEqual(len({arm for path in rs.PATHS.values() for arm in path}), 86)
        self.assertEqual(len(rs.INVENTORY['anchors']), 15)
        self.assertEqual(rs.LEVELS, (1/256, 1/16, 1/4, 1/2, 1., 1.5, 2., 3., 4., 6., 8., 12., 16., 32.,
                                     128., 1024., 16384.))

    def test_point_and_contrast_evidence(self):
        records = fixture('VisA')
        loader = lambda stage, ds, name: records[name]
        points, paired = rs.collect('VisA', loader)
        self.assertEqual(len(points), 87)
        self.assertEqual(len(paired), 86 * 6)
        self.assertEqual(sum(float(p['lam']) == 0 for p in points.values() if p['arm'] != rs.AP), 1)
        self.assertEqual(sum(p['role'] == 'p25_witness' for p in points.values()), 15)
        self.assertNotIn('previous_arm', points[rs.ZERO])
        fixed = points[rs.PATHS['fixed', 'base'][1]]
        off = points[rs.PATHS['off', 'base'][1]]
        self.assertEqual((fixed['previous_arm'], fixed['previous_lam'], fixed['previous_same_state']),
                         (rs.ZERO, 0, 0))
        self.assertEqual(off['previous_same_state'], 1)
        self.assertEqual((fixed['input_cells'], fixed['retained_cells']), (576, 192))
        self.assertEqual(fixed['micro_tp'], fixed['micro_tp_plus_vs_AP192'] + fixed['micro_tp_both_vs_AP192'])
        self.assertEqual(fixed['fp_n_vs_AP192'], fixed['normal'])
        self.assertAlmostEqual(fixed['score_changed_AP192_fraction'], fixed['score_changed_AP192'] / 2162)

        changed = next(row for row in records['paired'] if row['group'] == rs.AP)
        changed['joint_high'] += 1
        with self.assertRaisesRegex(ValueError, 'paired interval mismatch'):
            rs.collect('VisA', loader)
        changed['joint_high'] -= 1
        transfer = next(row for row in records['transfers'] if row['group'] == rs.AP)
        transfer['micro_tp_neither'] += 1
        with self.assertRaisesRegex(ValueError, 'alarm transfers disagree'):
            rs.collect('VisA', loader)
        transfer['micro_tp_neither'] -= 1
        next(row for row in records['quality'] if row['arm'] == rs.ZERO)['lam'] = 1/256
        with self.assertRaisesRegex(ValueError, 'endpoint specification mismatch'):
            rs.collect('VisA', loader)

    def test_formal_preview_and_read_only_verify(self):
        with TemporaryDirectory(dir='/tmp') as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            for ds in exports.DATASETS:
                exported_fixture(root, ds)
            formal = root / 'formal'
            preview = root / 'tmp' / 'rs_curves' / 'VisA'
            with patch.object(exports, '_destination', side_effect=lambda stage, ds: root / 'evaluation' / ds), \
                    patch.object(rs, 'OUT', formal), patch.dict('os.environ', R=directory, CUDA_VISIBLE_DEVICES=''):
                for args in (('--preview', 'VisA'), ('--preview', 'VisA', '--verify'), (), ('--verify',)):
                    with patch.object(sys, 'argv', ['rs_curves', *args]):
                        rs.main()
                    if '--preview' in args:
                        self.assertFalse(formal.exists())
                        self.assertTrue((preview / 'operating_point.svg').is_file())

                inventory = {name + '.svg' for name in rs.FIGURES} | {'points.csv', 'paired_AP192.csv', 'sources.csv'}
                self.assertEqual({path.name for path in formal.iterdir()}, inventory)
                with (formal / 'points.csv').open(newline='') as source:
                    self.assertEqual(len(list(csv.DictReader(source))), 3 * 87)
                with (formal / 'sources.csv').open(newline='') as source:
                    receipt = next(csv.DictReader(source))
                index = root / 'evaluation' / 'VisA' / exports.INDEX
                self.assertEqual(receipt['receipt_sha256'], 'f' * 64)
                self.assertEqual(receipt['export_index_sha256'], sha256(index.read_bytes()).hexdigest())
                with self.assertRaisesRegex(ValueError, 'receipt or inventory mismatch'):
                    list(rs.source_rows('VisA', index.read_bytes().replace(b'f' * 64, b'e' * 64, 1)))
                for name in rs.FIGURES:
                    svg = ElementTree.parse(formal / f'{name}.svg')
                    title = svg.getroot().find('{http://www.w3.org/2000/svg}title')
                    self.assertIn('E006 P25', title.text)
                corrupt = formal / 'operating_point.svg'
                corrupt.write_bytes(b'corrupt')
                with patch.object(sys, 'argv', ['rs_curves', '--verify']), \
                        self.assertRaisesRegex(ValueError, 'curve bytes differ'):
                    rs.main()
                self.assertEqual(corrupt.read_bytes(), b'corrupt')
                corrupt.unlink()
                with patch.object(sys, 'argv', ['rs_curves', '--verify']), \
                        self.assertRaisesRegex(ValueError, 'curve output inventory differs'):
                    rs.main()
                self.assertFalse(corrupt.exists())
                shard = root / 'evaluation' / 'VisA' / 'quality.csv'
                shard.write_bytes(shard.read_bytes() + b'corrupt')
                with patch.object(sys, 'argv', ['rs_curves', '--preview', 'VisA', '--verify']), \
                        self.assertRaisesRegex(ValueError, 'Shard differs'):
                    rs.main()

    def test_charts_keep_zero_separate_and_labels_legible(self):
        import matplotlib as mpl

        mpl.use('Agg')
        from matplotlib import pyplot as plt

        tables = {}
        for ds in exports.DATASETS:
            records = fixture(ds)
            tables[ds], _ = rs.collect(ds, lambda stage, dataset, name: records[name])
        for name in rs.FIGURES:
            with self.subTest(figure=name):
                fig = rs.draw(plt, tables, name)
                self.addCleanup(plt.close, fig)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                artists = list(fig.texts)
                for zero, positive in zip(fig.axes[::2], fig.axes[1::2], strict=True):
                    self.assertEqual(zero.get_xscale(), 'linear')
                    self.assertEqual(positive.get_xscale(), 'log')
                    self.assertEqual(len(positive.lines[:10:2]), 5)
                    for line in positive.lines[:10:2]:
                        self.assertEqual(tuple(line.get_xdata()), rs.LEVELS)
                    for line in positive.lines[1:10:2]:
                        self.assertEqual(tuple(line.get_xdata()), (2., 4., 8.))
                    for ax in (zero, positive):
                        artists.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
                        for axis in (ax.xaxis, ax.yaxis):
                            lo, hi = sorted(axis.get_view_interval())
                            artists.extend(tick.label1 for tick in axis.get_major_ticks()
                                           if lo <= tick.get_loc() <= hi)
                boxes = [(a.get_text(), a.get_window_extent(renderer)) for a in artists
                         if a.get_visible() and a.get_text()]
                boxes.extend(('legend', legend.get_window_extent(renderer)) for legend in fig.legends)
                for label, box in boxes:
                    self.assertTrue(fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1),
                                    f'outside figure: {label}, {box}')
                self.assertEqual([(x, y) for (x, a), (y, b) in combinations(boxes, 2) if a.overlaps(b)], [])


if __name__ == '__main__':
    unittest.main()
