"""Small invented tables. The production file reader is never used."""
import json
import unittest
from unittest.mock import patch

from value import model


def fixture():
    data = {p:[] for p in model.SOURCES}
    for stage, folder in model._CROSS.items():
        for arm in 'LMHN':
            pool = model._pool(stage,arm)
            if arm != 'N':
                data[model._E1/'timing.csv'].append(dict(stage=stage,arm=arm,mode='vision',
                    scope='pooled',n=88,p50=.16,p95=.192))
            for i in range(7):
                db = 'a2' if i < 4 else 'real'
                category = f'product{i}'
                # Four model alarms in Real, only two in A2. No missed stratum in Real.
                a2 = db == 'a2'
                detected = 2 if a2 else 4
                data[model._E1/'scores.csv'].append(dict(stage=stage,arm=arm,dataset=db,
                    category=category,layer='16',support='ref',ref='M',status='passed',
                    tiny=4,tiny_groups=4,tiny_detected=detected,tiny_missed=4-detected,
                    normal=5,normal_groups=5,false_positives=2,tiny_recall=detected/4,fpr=.4))
                for m in pool:
                    key = dict(arm=arm,method=m,db=db,category=category)
                    pair = dict(**key,comparison='fixed_model_M',model_role='ref',model_scale='M',ref='main')
                    data[model._E2/stage/'by-class.csv'].append(dict(**key,coverage=.75,
                        miss=.25,gated_coverage=.5,tiny_open=.75,false_open=.6,p50_ms=21,
                        tiny_images_scored=4,tiny_groups_scored=4,tiny_regions_scored=4,
                        tiny_regions_covered_50_draws=3,tiny_complete_miss_draws=1,
                        tiny_open_images=3,normal_images_calibrated=5,false_open_images=3))
                    data[folder/'complementarity.csv.gz'].append(dict(**pair,kind='tiny',
                        planned_images=4,jointly_successful_images=4,localized_images=4,
                        localized_groups=4,regions=4,signal_half_coverage=.75,model_half_coverage=.5,
                        signal_fully_missed_images=1,model_fully_missed_images=2,
                        regions_signal_only=2,regions_model_only=1,regions_both=1,regions_neither=0,
                        images_signal_only=2,images_model_only=1,images_both=1,images_neither=0))
                    data[folder/'normal_joint.csv.gz'].append(dict(**pair,planned_normals=5,
                        paired_normal_images=5,paired_normal_groups=5,images_signal_only=2,
                        groups_signal_only=2,groups_neither=1,groups_model_only=1,groups_both=1,
                        same_image_shared_false_open_groups=1,
                        images_model_only=1,images_both=1,images_neither=1))
                    table = data[folder/'tiny_by_model_detection.csv.gz']
                    table.append(dict(**pair,model_detection='detected',images=detected,
                                      regions=detected,signal_fully_missed_images=int(not a2)))
                    if a2:
                        table.append(dict(**pair,model_detection='missed',images=2,
                                          regions=2,signal_fully_missed_images=1))
            for m in pool:
                data[model._E2/stage/'base.csv'].append(dict(arm=arm,method=m,
                    coverage=.75,miss=.25,gated_coverage=.5,tiny_open=.75,false_open=.6,
                    p50_ms=24,p95_ms=42,tiny_images_scored=28,tiny_groups_scored=28,
                    tiny_regions_scored=28,tiny_complete_miss_draws=7,normal_images_calibrated=35,
                    tiny_open_images=21,false_open_images=21))
                if stage == 'P3':
                    data[model._SPATIAL].append(dict(arm=arm,method=m,ref='main',db='equal-db',
                        signal_coverage=.75,model_coverage=.5,signal_miss=.25,model_miss=.5,
                        images=28,groups=28,classes=7,signal_only=.5,model_only=.25,both=.25,
                        neither=0,regions_signal_only=14,regions_model_only=7,regions_both=7,
                        regions_neither=0))
    return {path:[{k:str(v) for k,v in row.items()} for row in table] for path,table in data.items()}


class ModelTest(unittest.TestCase):
    def test_in_memory_panels(self):
        data = fixture()
        with patch.object(model, '_read', side_effect=data.__getitem__) as read:
            tables = model.build()
            self.assertEqual({call.args[0] for call in read.call_args_list}, set(model.SOURCES))
        json.dumps(tables, allow_nan=False)
        self.assertEqual(len(tables['model']), 4*(32+5))
        self.assertEqual(len(tables['model_classes']), 7*4*(32+5))
        self.assertEqual(len(tables['vision']), 8)
        for row in tables['vision']:
            self.assertEqual(row['tiny_recall'], .75)
            self.assertAlmostEqual(row['fpr'], .4)
            self.assertEqual(row['p50_ms'], None if row['arm']=='N' else 160.)
        for row in tables['model']:
            self.assertEqual(row['signal_ref'], row['arm'] if row['method'][0]=='R' else None)
            self.assertEqual(row['signal_only'], .5 if row['stage']=='P3' else None)
            self.assertEqual(row['p50_ms'], 24.)
            self.assertEqual(row['model_tiny_missed'], 8)
            self.assertEqual(row['contact_on_model_misses'], 4)
            self.assertIsNone(row['half_images_on_model_misses'])
            self.assertEqual((row['extra_tiny_low'],row['extra_tiny_high']), (4,8))
            self.assertEqual(row['extra_false_opens'], 14)
            self.assertEqual(row['extra_false_groups'], 14)
            self.assertEqual(row['regions_signal_only'], 14)
            self.assertEqual((row['exclusive_regions_low'],row['exclusive_regions_high']), (0,0))

    def test_bounds_in_a_common_universe(self):
        rows = [dict(regions_signal_only=n,regions_neither=10-n,model_missed_images=2,
                     regions_both=2,regions_model_only=6,
                     images_model_only=4,images_both=2,model_coverage=.5) for n in [8,3,1]]
        model._exclusive(rows)
        self.assertEqual({(x['model_exclusive_low'],x['model_exclusive_high']) for x in rows},{(2,6)})
        self.assertEqual({(x['uncovered_low'],x['uncovered_high']) for x in rows},{(0,2)})
        self.assertEqual([(x['exclusive_regions_low'],x['exclusive_regions_high']) for x in rows],
                         [(4,7),(0,2),(0,1)])
        rows[2]['regions_neither'] = 8
        with self.assertRaises(ValueError):
            model._exclusive(rows)

    def test_support_and_weights_cannot_drift(self):
        for path, key in [(model._CROSS['P2b']/'complementarity.csv.gz','localized_groups'),
                          (model._CROSS['P2b']/'normal_joint.csv.gz','images_signal_only'),
                          (model._CROSS['P2b']/'tiny_by_model_detection.csv.gz','images'),
                          (model._SPATIAL,'model_only')]:
            with self.subTest(key=key):
                data = fixture()
                data[path][0][key] = '0'
                with patch.object(model, '_read', side_effect=data.__getitem__), self.assertRaises(ValueError):
                    model.build()


if __name__ == '__main__':
    unittest.main()
