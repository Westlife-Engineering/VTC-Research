"""CPU fixtures for the P19 curve inventory, source lineage and SVG layout."""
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

from extension.gpu_reports import export_assess as exporter
from extension.spatial_coverage import wc_curves as wc


def interval(tags, metric, point, width, joint_valid=True):
    row = dict(tags, metric=metric, delta=point, low=point - .02, high=point + .02, valid=2000,
               radius=.1, joint_low=point - .1, joint_high=point + .1, family=width)
    if joint_valid:
        row['joint_valid'] = 2000
    return row


def count_cells(metric, left, right, n):
    both = min(left, right)
    return {f'{metric}_{side}': value for side, value in zip(
        ('plus', 'minus', 'both', 'neither'), (left - both, right - both, both, n - max(left, right)))}


def fixture(ds):
    records = {name: [] for name in wc.TABLES}
    n_micro = 8 if ds == 'KSDD2' else 14
    cohort = dict(normal=60, positive=40, micro=n_micro)
    arms = tuple(dict.fromkeys((*wc.ARMS, *(b for edges in wc.FAMILIES.values() for _, b in edges))))
    arms += tuple(f'Control{i}' for i in range(347 - len(arms)))
    quality = {}
    for i, arm in enumerate(arms):
        micro_tp = i % (n_micro + 1)
        quality[arm] = dict(dataset=ds, category='ALL', arm=arm, **cohort, micro_tp=micro_tp,
                            fp=i % 10, high_texture_fp=min(i % 10, i % 4), tp=micro_tp + 20 + i % 6,
                            auroc=.55 + i % 11 / 100, ap=.4 + i % 47 / 200, micro_at_05=i % 11 / 10,
                            optional='' if i % 2 else i)
    records['quality'].extend(quality.values())
    for group, family in wc.FAMILIES.items():
        for a, b in family:
            tags = dict(dataset=ds, group=group, arm=a, reference=b)
            left, right = quality[a], quality[b]
            records['paired'].extend(interval(tags, m, left[m] - right[m], len(family)) for m in wc.METRICS)
            transfer = tags.copy()
            sizes = {m: cohort[c] for m, c in wc.COUNT_COHORTS.items()} | {'high_texture_fp': 6}
            for m, n in sizes.items():
                transfer.update(count_cells(m, left[m], right[m], n))
            records['transfers'].append(transfer)
    for term, parts in wc.TERMS.items():
        tags = dict(dataset=ds, group=wc.GRID_GROUP, contrast=term)
        for metric in wc.METRICS:
            point = sum(weight * quality[a][metric] for a, weight in parts)
            records['interactions'].append(interval(tags, metric, point, len(wc.TERMS), False))
    for phase, stratum, images, micro_images in (
        ('normal', 'all', 30, 0), ('test', 'all', 100, n_micro), ('test', 'normal', 60, 0),
        ('test', 'micro', n_micro, n_micro), ('test', 'defect', 40, n_micro), ('test', 'other', 40 - n_micro, 0),
    ):
        for i, a in enumerate(wc.ARMS):
            for category in ('ALL', 'product'):
                group = dict(dataset=ds, category=category, phase=phase, stratum=stratum, arm=a)
                records['wc_diagnostics'].append(
                    dict(group, images=images, gain_sum_mean=212 + i, anomaly_contribution_mean=3 * i % 32))
                for ref in wc.MECHANISM_REFS:
                    same = images if a == ref else 0
                    tags = dict(group, reference=ref, images=images)
                    mask_delta = (i % 8 - 4) / 50 if micro_images else ''
                    if a == ref and micro_images:
                        mask_delta = 0
                    records['wc_selection'].append(dict(
                        tags, same_set_images=same, micro_images=micro_images, micro_coverage_delta_mean=mask_delta,
                        top6_192_delta_mean=0 if same else (i % 11 - 5) / 10,
                        top96_delta_mean=0 if same else (i % 13 - 6) / 6))
                    left, right = quality[a], quality[ref]
                    metric = {'micro': 'micro_tp', 'normal': 'fp', 'defect': 'tp'}.get(stratum)
                    delta = left[metric] - right[metric] if metric else 0
                    for scope in ('all', 'same' if same else 'different'):
                        records['wc_response'].append(dict(
                            tags, selection_scope=scope, alarm_on_images=max(delta, 0),
                            alarm_off_images=max(-delta, 0),
                            cutoff_adjusted_delta_mean='' if phase == 'normal' else (i % 10 - 5) / 30))
    records['wc_mechanism_sources'].append(dict(dataset=ds, source='fixture', path='runs/synthetic',
                                                sha256='a' * 64))
    return records


def exported_fixture(folder, ds):
    report = folder / f'synthetic-{ds}' / 'report'
    report.mkdir(parents=True)
    files = {}
    for name, rows in fixture(ds).items():
        (filename, raw), = wc.csv_files(name, rows)
        (report / filename).write_bytes(raw)
        files[name] = dict(rows=len(rows), bytes=len(raw), sha256=sha256(raw).hexdigest())
    shards = exporter._prepare('P19', report, files, 'c' * 64)
    exporter._publish(folder / 'evaluation' / ds, shards)


class CurvesTest(unittest.TestCase):
    def test_frozen_design(self):
        self.assertEqual(len(wc.DESIGN), 60)
        self.assertEqual(sum(map(len, wc.FAMILIES.values())), 869)
        self.assertEqual(len(wc.TERMS), 39)
        strong = dict(wc.TERMS['beta*local'])
        self.assertEqual(strong['WC13'], .0625)
        self.assertEqual(strong['WC14'], -.0625)
        self.assertEqual(strong['WC15'], -.0625)
        self.assertEqual(strong['WC16'], .0625)
        self.assertEqual(wc.FAMILIES['axis_variance'][0], ('WC01', 'WC00'))
        self.assertEqual(wc.FAMILIES['axis_weight'][-1], ('WC11', 'WC05'))

    def test_evidence_validation_and_mechanism_axes(self):
        data = fixture('VisA')
        loader = lambda stage, ds, name: data[name]
        plot, published = wc.collect('VisA', loader)
        self.assertEqual(len(plot.paired), 869 * 6)
        self.assertEqual(len(plot.interactions), 39 * 6)
        self.assertEqual(len(published['wc_diagnostics']), 6 * 60)
        self.assertIn('+0.0625*WC13', next(r['terms'] for r in published['interactions']
                                          if r['contrast'] == 'beta*local'))
        points = list(wc.mechanism_points('VisA', plot))
        self.assertEqual(len(points), 60)
        point = points[1]
        self.assertEqual(point['arm'], 'WC01')
        self.assertEqual(point['micro_top6_delta_cells'], -.4)
        self.assertEqual(point['micro_mask_delta_pp'], -6.)
        self.assertAlmostEqual(point['normal_outside_top96_delta_cells'], 5 / 6)
        self.assertEqual(point['micro_net_alarms'], 1)
        self.assertEqual((point['micro_gain_sum'], point['micro_anomaly_contribution']), (213., 3.))
        data['paired'][0]['joint_low'] = 500
        with self.assertRaisesRegex(ValueError, 'inconsistent P19 interval'):
            wc.collect('VisA', loader)

    def test_transition_and_cohort_disagreements(self):
        data = fixture('MVTec')
        loader = lambda stage, ds, name: data[name]
        row = data['transfers'][0]
        row['micro_tp_neither'] += 1
        with self.assertRaisesRegex(ValueError, 'inconsistent P19 alarm transitions'):
            wc.collect('MVTec', loader)
        row['micro_tp_neither'] -= 1
        row = next(r for r in data['wc_response'] if
                   (r['category'], r['phase'], r['stratum'], r['reference'], r['selection_scope'])
                   == ('ALL', 'test', 'micro', 'AP192', 'all'))
        row['alarm_on_images'] += 1
        with self.assertRaisesRegex(ValueError, 'formal test alarms'):
            wc.collect('MVTec', loader)
        row['alarm_on_images'] -= 1
        row['images'] -= 1
        with self.assertRaisesRegex(ValueError, 'response denominator'):
            wc.collect('MVTec', loader)

    def test_shards_keep_complete_csv_records(self):
        with patch.object(exporter, 'LIMIT', 45):
            parts = dict(wc.csv_files('source', [
                dict(a=1, text='one,"two"\nthree'), dict(a=2, text='名' * 7), dict(a=3, text='4')]))
        self.assertEqual(tuple(parts), ('source.part0001.csv', 'source.part0002.csv'))
        rows = [row for raw in parts.values() for row in csv.DictReader(io.StringIO(raw.decode()))]
        self.assertEqual(rows, [dict(a='1', text='one,"two"\nthree'), dict(a='2', text='名' * 7),
                                dict(a='3', text='4')])

    def test_preview_formal_and_readonly_verification(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for ds in wc.DATASETS:
                exported_fixture(root, ds)
            formal = root / 'formal'
            evaluation = root / 'evaluation'
            with patch.object(wc, 'EXPORTED', evaluation), patch.object(wc, 'OUT', formal), \
                    patch.object(exporter, '_destination', side_effect=lambda stage, ds: evaluation / ds), \
                    patch.dict('os.environ', {'R': tmp, 'CUDA_VISIBLE_DEVICES': ''}):
                for args in (('wc_curves', '--preview', 'VisA'), ('wc_curves', '--preview', 'VisA', '--verify'),
                             ('wc_curves',), ('wc_curves', '--verify')):
                    with patch.object(sys, 'argv', list(args)):
                        wc.main()
                    if '--preview' in args:
                        self.assertFalse(formal.exists())
                        self.assertTrue((root / 'tmp/wc_curves/VisA/coverage_width.svg').is_file())
                names = {p.name for p in formal.iterdir()}
                self.assertEqual(names, {name + '.svg' for name in wc.FIGURES}
                                 | {name + '.csv' for name in (*wc.TABLES, 'design', 'sources', 'mechanism_points')})
                self.assertTrue(all(0 < p.stat().st_size < wc.LIMIT for p in formal.iterdir()))
                for name in wc.FIGURES:
                    svg = ElementTree.parse(formal / (name + '.svg'))
                    self.assertIn('E006 P19', svg.getroot().find('{http://www.w3.org/2000/svg}title').text)
                source = next(csv.DictReader(io.StringIO((formal / 'sources.csv').read_text())))
                self.assertEqual(source['export_index'], 'results/evaluation/VisA/index.csv')
                self.assertEqual(source['receipt_sha256'], 'c' * 64)
                index = (evaluation / 'VisA' / exporter.INDEX).read_bytes()
                with self.assertRaisesRegex(ValueError, 'multiple assessment receipts'):
                    list(wc.source_rows('VisA', index.replace(b'c' * 64, b'd' * 64, 1)))
                target = formal / 'coverage_width.svg'
                target.write_bytes(b'corrupted')
                with patch.object(sys, 'argv', ['wc_curves', '--verify']), \
                        self.assertRaisesRegex(ValueError, 'bytes differ'):
                    wc.main()
                self.assertEqual(target.read_bytes(), b'corrupted')
                target.unlink()
                with patch.object(sys, 'argv', ['wc_curves', '--verify']), \
                        self.assertRaisesRegex(ValueError, 'inventory differs'):
                    wc.main()
                self.assertFalse(target.exists())
                shard = evaluation / 'VisA' / 'quality.csv'
                shard.write_bytes(shard.read_bytes() + b'corrupted')
                with patch.object(sys, 'argv', ['wc_curves', '--preview', 'VisA', '--verify']), \
                        self.assertRaisesRegex(ValueError, 'Shard differs'):
                    wc.main()

    def test_layout_text_fits_for_three_datasets(self):
        import matplotlib as mpl

        mpl.use('Agg')
        from matplotlib import pyplot as plt

        tables = {}
        for ds in wc.DATASETS:
            data = fixture(ds)
            tables[ds], _ = wc.collect(ds, lambda stage, dataset, name: data[name])
        for name, draw in wc.FIGURES.items():
            with self.subTest(figure=name):
                fig = draw(plt, tables)
                self.addCleanup(plt.close, fig)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                artists = list(fig.texts)
                for ax in fig.axes:
                    artists.extend([ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts])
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
                overlaps = [(x, y) for (x, a), (y, b) in combinations(boxes, 2) if a.overlaps(b)]
                self.assertEqual(overlaps, [])


if __name__ == '__main__':
    unittest.main()
