"""Read-only checks. Exercise the publication layer without unaccepted test predictions."""
from collections import defaultdict
import unittest
import factor_release as f


class TestFactorRelease(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(219,len(f.COMBINED))
        self.assertEqual(213,len(f.HOST))
        self.assertEqual(155,len([a for a in f.COMBINED if f.schema(a)['source']=='new']))
        self.assertFalse(set(f.HOST)&(set(f.EXTERNAL)|set(f.DIRECT)|{'D'}))
        self.assertEqual(195,len(f.axes.AXES))
        self.assertEqual(578,sum(map(len,f.axes.AXES.values())))

    def test_screen(self):
        ref=dict(micro_tp='14',fp='4',auroc='.91')
        test=dict(micro_tp='15',fp='13',auroc='.905')
        self.assertTrue(f.passes(test,ref,True))
        self.assertFalse(f.passes(test,ref))
        for change in (dict(fp='14'),dict(micro_tp='14'),dict(auroc='.904999')):
            self.assertFalse(f.passes({**test,**change},ref,True))

    def test_publication_on_synthetic_extension(self):
        # Use archived metrics and repeat ST only for the synthetic additions. No quality claim.
        q=[dict(r) for r in f.csv_rows(f.HERE/'results/quality.csv') if r['dataset']=='VisA']
        q.extend(dict(q[f.ALL.index('ST')],arm=a) for a in f.ADDED)
        coverage=[dict(arm=a,subset='micro',prefix='192',tp=q[f.ALL.index('ST')]['micro_tp'])
                  for a in f.ADDED]
        sens=[]
        for r in q:
            for k,key in [('normal','fp'),('micro','micro_tp')]:
                count=int(r[key])
                sens.append(dict(arm=r['arm'],phase='test',category='ALL',subset=k,
                                 alarms_lower=count+1,alarms_exact=count,alarms_upper=count,ties=1))
        src=dict(quality=q,threshold_sensitivity=sens,leave_one_product=[],
                 factor_coverage=coverage,screening=[v for v in f.csv_rows(f.HERE/'results/screening.csv')
                                                    if v['dataset']=='VisA'])
        rows=f.build('VisA',src)
        output=defaultdict(list)
        f.axis_tables('VisA',rows,output)
        self.assertEqual(219,len(rows))
        self.assertEqual(585,len(output['axis_regions']))
        self.assertEqual(578,len(output['axis_grid']))
        self.assertEqual(5,sum(v['dual'] for v in rows if v['arm'] in f.ALL[13:59]))
        self.assertTrue(all(v['dual']==0 for v in rows[64:]))
        self.assertTrue(all('dominators_3' in v for v in rows if v['arm'] in f.HOST))
        st=rows[f.ALL.index('ST')]
        self.assertEqual((0,0),(st['dual_independent'],st['AP192_independent']))
        self.assertEqual('',st['omitted_dual'])


if __name__=='__main__':
    unittest.main(verbosity=2)
