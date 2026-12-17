"""CPU invariants for the GPU queue, acceptance and readback. No current test scores."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import industrial6
from common6 import put

import numpy as np

from common6 import DS, HISTORY, ALL, SELECTORS, R, cohort, digest, hashfile
from contract6 import items_for, job_key, save_row
from history6 import Archive
import routes
from stage6 import (audit_one, dependencies, development, layout, scores_to_disk, stages,
                    thresholds)
from test_routes import _full_inputs


class TestStages(unittest.TestCase):
    def test_layout(self):
        counts=Counter()
        seen=set()
        unique=set()
        parents={}
        bank=set()
        for stage in stages():
            tag,mode,phase,datasets,_=stage
            parents[tag]=dependencies(stage)
            if phase=='test':
                self.assertIn('cal-'+datasets[0],parents[tag])
                self.assertIn('inputs-test-'+datasets[0],parents[tag])
            if phase in ('cal','test'):
                self.assertTrue({'banks','dev','smoke'}.issubset(parents[tag]))
            for key,job in layout(stage):
                data=items_for(job)
                self.assertNotIn(key,seen)
                seen.add(key)
                counts[mode]+=len(data)
                if mode=='bank':
                    self.assertNotIn(job['category'],bank)
                    bank.add(job['category'])
                if mode=='quality':
                    for s in data:
                        self.assertNotIn(s['id'],unique)
                        unique.add(s['id'])
                if mode=='replay' and phase!='smoke':
                    self.assertEqual(job['start'],0)
                    self.assertEqual(job['stop'],2)
        self.assertEqual(len(bank),28)
        self.assertIn('replay-smoke-KSDD2',parents['dev'])
        self.assertEqual(min(seen),job_key(0,'banks','surface'))
        self.assertEqual(counts,Counter(bank=876,quality=17030,replay=128))

    def test_diagnostic_ranking(self):
        q=[{'gold':y} for y in (1,0,1,0)]
        pred=np.tile(np.array([[1.0,1.0,3.0,0.0]]).T,(1,64))
        result=development(q,pred)
        self.assertEqual(list(result),list(ALL))
        self.assertAlmostEqual(result['D']['ap'],.5+.5*2/3)
        self.assertAlmostEqual(result['D']['auroc'],.875)

    def test_replay_record(self):
        tag='replay-smoke-KSDD2'
        shard=next(layout(next(s for s in stages() if s[0]==tag)))[1]
        job=dict(shard,stamp='test',run='fake')
        s=items_for(shard)[0]
        old=Archive().get(s)
        outputs={a:dict(x) for a,x in old['arms'].items()}
        for a in ('AN','ST','DY'):
            outputs[a].update(anomaly=old['a0'])
        row=dict(fingerprint=digest(job),stamp='test',run='fake',phase='smoke',start=0,end=1,
                 image=s['sha256'],verified=list(HISTORY),mapping=old['mapping'],bank=old['bank'],
                 previous=old['run'],shard=old['shard'],first_line=old['first_line'],
                 replayed=outputs,**{k:s[k] for k in ('id','split','source','group_id','category')})
        with tempfile.TemporaryDirectory(dir=R/'runs') as tmp:
            rec=save_row(Path(tmp),1,row,digest(job))
            self.assertEqual(audit_one(s,rec,job,old,None,None)[0],row)
            row['replayed']['ST']['s']+=1.e-8
            rec=save_row(Path(tmp),2,row,digest(job))
            with self.assertRaisesRegex(ValueError,'old replay ST'):
                audit_one(s,rec,job,old,None,None)

    def test_calibration_roundtrip(self):
        # Exercise the exact immutable 64-column format using the old KSDD2 normal records.
        ds='KSDD2'
        q=cohort(ds,'cal')[1]
        archive=Archive()
        old=[archive.get(s)['arms'] for s in q]
        synthetic={s['id']:[o[a if a in HISTORY else 'V']['s'] for a in ALL] for s,o in zip(q,old)}
        with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
            folder=Path(tmp)
            scores=scores_to_disk(folder,synthetic,q)
            report=thresholds(folder,ds,q,scores)
            self.assertEqual(hashfile(folder/'cuts.json'),report['cuts_sha256'])
            self.assertFalse((folder/'cuts.json').stat().st_mode&0o222)
            self.assertEqual(report['historical_cutoffs'],5)
            put(folder/'accepted.json',dict(report,phase='cal',datasets=[ds]))
            with patch('industrial6.run_dir',return_value=folder):
                self.assertEqual(industrial6.boundary(ds,'test'),report['cuts_sha256'])
                with self.assertRaisesRegex(ValueError,'unsealed calibration'):
                    industrial6.boundary('VisA','test')
            self.assertEqual(report,thresholds(folder,ds,q,scores))
            with self.assertRaisesRegex(ValueError,'differ'):
                scores_to_disk(folder,synthetic,q[::-1])

    def test_single_and_reverse_selection(self):
        inputs=_full_inputs()
        shared=routes.select_routes(**inputs)
        reverse=routes.select_routes(**inputs,config_ids=tuple(reversed(SELECTORS)))
        for a in SELECTORS:
            with self.subTest(arm=a):
                single=routes.select_routes(**inputs,config_ids=(a,))
                key=single.anomaly_keys[a]
                np.testing.assert_array_equal(single.orders[a],shared.orders[a])
                np.testing.assert_array_equal(reverse.orders[a],shared.orders[a])
                np.testing.assert_array_equal(single.anomalies[key],shared.anomalies[key])
                self.assertEqual(shared.diagnostics[a],single.diagnostics[a])


if __name__=='__main__':
    unittest.main()

