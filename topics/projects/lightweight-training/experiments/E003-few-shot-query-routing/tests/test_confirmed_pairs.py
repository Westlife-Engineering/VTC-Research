import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import confirmed_pairs as pairs
import engine as e
from analysis_record import METHODS, RAW, REPORTS
from dispatch import confirmation_code
from quality import csv_table


class ConfirmedPairs(TestCase):
    def fixture(self, root):
        lock = root / 'locked'
        lock.mkdir()
        items, index, reports = [], {}, {s: {} for s in pairs.SPLITS}
        conditions = [(42, False, 3, 42), (2027, False, 3, 42), (42, True, 3, 42),
                      (42, False, 3, 43), (42, False, 3, 44), (42, False, 1, 42)]
        for i, (tag, (seed, reorder, batch, model)) in enumerate(zip(('main', *pairs.REPEATS), conditions)):
            names = ['k16.a', 'k16.b', 'k16.c'] if tag == 'main' else ['k16.a', 'k16.b']
            directed = [['k16.a', 'k16.b'], ['k16.b', 'k16.c']] if tag == 'main' else [['k16.a', 'k16.b']]
            arms = {n: dict(name=n, k=16, model=dict(seed=model)) for n in names}
            parent = '20270101T000000Z-gpu41-' + f'{i:032x}'
            sources = [dict(path=str(root / 'runs' / parent / 'attempt-01' / 'worker-0'), arms=names)]
            threshold = dict(value=0.5, operator='>', target_fpr=0.1, calibration_n=48,
                             max_calibration_alarms=4, calibration_alarms=4)
            thresholds = {name: threshold for name in names}
            design = dict(pairs=directed, groups={}, controls=[], coverage=[])
            item = dict(tag=tag, decision='fixed', design=design, arms=names, support_seed=seed,
                        reorder=reorder, batch=batch, model_seed=model, attempts=[parent + '/attempt-01'])
            items.append(item)
            frozen = lock / (tag + '.json')
            e.write(frozen, dict(arms=list(arms.values()), thresholds=thresholds, sources=sources,
                                 support_seed=seed, reorder=reorder, batch=batch))
            index[tag] = dict(arms=len(names), sha256=e.digest(frozen))
            for split in pairs.SPLITS:
                path = root / split / tag
                path.mkdir(parents=True)
                scores = {name: dict(arm=name, k=16, threshold=0.5, visible_joint=j + 3,
                                     visible_recall=j + 7, normal_fpr=2, invisible_fpr=1,
                                     threshold_visible_recall=6,threshold_normal_fpr=3,threshold_invisible_fpr=2)
                          for j, name in enumerate(names)}
                csv_table(path / 'arms.csv', scores.values())
                csv_table(path / 'pairs.csv', [
                    dict(base=a, other=b, n=96, net=1, before=scores[a]['visible_joint'],
                         rescued=2, lost=1, retained=scores[a]['visible_joint'] - 1,
                         ci_lo=-0.02 if b == 'k16.c' else 0.001, ci_hi=0.06,
                         normal_fpr=0, invisible_fpr=0, visible_recall=1) for a, b in directed])
                e.write(path / 'thresholds.json', thresholds)
                # The reducer verifies these outputs by hash and consumes only its compact tables.
                for name in REPORTS - {'thresholds.json', 'arms.csv'}:
                    (path / name).write_bytes(name.encode())
                receipt = path / 'receipt.json'
                e.write(receipt, dict(split=split, seed=seed, reorder=reorder, batch=batch,
                                      n=192, sources=sources, arms=arms, contrasts=directed,
                                      groups={}, controls=[], coverage=[],
                                      analysis={n: e.digest(pairs.HERE / n) for n in METHODS},
                                      outputs={p.name: e.digest(p) for p in path.iterdir()}))
                reports[split][tag] = receipt
        e.write(lock / 'selection.json', dict(decision='locked synthetic conditions', conditions=items,
                                               deployment_pairs=[dict(family='test',base='k16.a',other='k16.b')]))
        e.write(lock / 'index.json', dict(code=confirmation_code(), selection=e.digest(lock / 'selection.json'),
                                         conditions=index))
        return lock, reports['dev1'], reports['dev2']

    def test_report_preserves_direction_and_missing_cells(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            lock, dev1, dev2 = self.fixture(root)
            out = root / 'comparison'
            with patch.object(pairs, 'verify_sources', return_value=({'run'}, {('m', 'd', 'e')})):
                rows = pairs.report(lock, dev1, dev2, out)
            first, second = rows
            self.assertEqual((first['base'], first['other']), ('k16.a', 'k16.b'))
            self.assertTrue(first['dev1_fpr_equal'])
            self.assertEqual(first['dev2_s43_net'], 1)
            self.assertEqual(first['expansion_screen'], 'strict_screen')
            self.assertTrue(second['positive_both'])
            self.assertFalse(second['dev2_ci_excludes_zero'])
            self.assertEqual(second['raw_screen'], 'pending_review')
            self.assertEqual(second['expansion_screen'], 'diagnostic')
            with (out / 'pairs.csv').open() as stream:
                self.assertEqual(list(csv.DictReader(stream))[1]['dev2_s43_net'], '')
            manifest = e.read(out / 'manifest.json')
            self.assertEqual(manifest['reports']['dev2']['main']['sha256'], e.digest(dev2['main']))
            self.assertEqual(manifest['outputs']['pairs.csv'], e.digest(out / 'pairs.csv'))

    def test_rejects_unsealed_output_and_wrong_condition(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            lock, dev1, dev2 = self.fixture(root)
            with patch.object(pairs, 'verify_sources', return_value=({'run'}, {('m', 'd', 'e')})):
                path = dev2['main'].parent / 'pairs.csv'
                path.write_text('unexpected bytes')
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    pairs.report(lock, dev1, dev2, root / 'broken')
                dev2['main'] = dev2['support']
                with self.assertRaisesRegex(ValueError, 'condition, arms or design'):
                    pairs.report(lock, dev1, dev2, root / 'mixed')
            self.assertFalse((root / 'broken').exists())
            self.assertFalse((root / 'mixed').exists())

    def test_screen_keeps_false_alarms_separate_from_direction(self):
        main = dict(positive=True, fpr_nonincrease=True, ci_excludes_zero=True, ci_lo=0.01)
        self.assertEqual(pairs.screen([main, main], [main, None]), 'pending_review')
        self.assertEqual(pairs.screen([main, main], [main, dict(main, fpr_nonincrease=False)]),
                         'pending_review')
        self.assertEqual(pairs.screen([main, main], [main, dict(main, positive=False)]), 'no_gain')

    def test_worker_source_must_match_its_condition_and_seal(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            registered = root / 'registry'
            registered.mkdir()
            run = root / 'runs' / 'run-1'
            worker = run / 'attempt-01' / 'worker-0'
            worker.mkdir(parents=True)
            index = root / 'index.json'
            fixed = root / 'main.json'
            e.write(fixed, {})
            arm = dict(name='a', k=16, model=dict(seed=42))
            job = dict(module='study', action='evaluate', split='dev2', support_seed=42, reorder=False,
                       batch=3, arms=[arm], freeze=str(fixed), freeze_hash=e.digest(fixed))
            config_sha = 'config'
            e.write(worker / 'resolved.json', dict(parent_config=config_sha, job=job, gpu=1))
            raw = {n: 'raw' for n in RAW}
            raw['resolved.json'] = e.digest(worker / 'resolved.json')
            inventory = {f'{worker.name}/{n}': dict(sha256=h) for n, h in raw.items()}
            src = dict(path=str(worker), files=raw, config=config_sha, arms=['a'])
            parent = dict(parent_run_ids=['dev1-run'])
            e.write(run / 'run-record.json', parent)
            e.write(registered / 'run-1.json', parent)
            cfg = dict(model='m', data='d', e001='e', spec=dict(
                confirmation=dict(index=str(index), sha256='index', tag='main'), jobs=[job]))
            doc = dict(split='dev2', arms={'a': arm}, sources=[src])
            item = dict(tag='main', support_seed=42, batch=3, reorder=False, arms=['a'])
            frozen = dict(sources=[dict(path=str(root / 'runs' / 'dev1-run' / 'attempt-01' / 'worker-0'))])
            with patch.object(e, 'ROOT', root), patch.object(pairs.record, 'parent_attempt',
                                                           return_value=(cfg, config_sha, inventory, {})):
                args = (doc, item, frozen, index, 'index', registered)
                self.assertEqual(pairs.verify_sources(*args), ({'run-1'}, {('m', 'd', 'e')}))
                inventory['worker-0/pred.jsonl']['sha256'] = 'wrong'
                with self.assertRaisesRegex(ValueError, 'worker seal differs'):
                    pairs.verify_sources(*args)
                inventory['worker-0/pred.jsonl']['sha256'] = raw['pred.jsonl']
                cfg['spec']['confirmation']['tag'] = 'support'
                with self.assertRaisesRegex(ValueError, 'wrong confirmation source'):
                    pairs.verify_sources(*args)

    def test_review_reversals_threshold_mismatch_and_diagnostics(self):
        scope={('a','b'):'position'}
        arms={(s,n):dict(threshold_normal_fpr=3,threshold_invisible_fpr=5,threshold_visible_recall=60)
              for s in pairs.SPLITS for n in ('a','b')}
        raw=dict(base='a',other='b',base_k=16,other_k=16,dev1_net=1,dev2_net=2,
                 dev1_options_net=1,dev2_options_net=1,dev1_b1_net=None,dev2_b1_net=None,
                 expansion_screen='strict_screen')
        for change in ('none','reverse','unmatched','over_cap','diagnostic'):
            data={k:v.copy() for k,v in arms.items()}
            out=raw.copy()
            if change=='reverse':
                out['dev1_options_net']=-1
            if change=='unmatched':
                data['dev2','a']['threshold_invisible_fpr']=4
            if change=='over_cap':
                for n in ('a','b'):
                    data['dev2',n]['threshold_normal_fpr']=5
            pairs.annotate(out,data,scope if change!='diagnostic' else {})
            expected={'none':'strict_screen','diagnostic':'diagnostic'}.get(change,'pending_review')
            self.assertEqual((out['raw_screen'],out['expansion_screen']),('strict_screen',expected))
            self.assertEqual(out['dev1_options_reversed'],change=='reverse')
            self.assertIsNone(out['dev1_b1_reversed'])
        with self.assertRaisesRegex(ValueError,'cross-budget'):
            pairs.annotate(dict(raw,other_k=64),arms,scope)
