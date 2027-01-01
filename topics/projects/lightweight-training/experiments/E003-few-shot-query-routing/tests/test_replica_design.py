import unittest
import matrix as m
import replica_design as rd


class MatchedSeeds(unittest.TestCase):
    def test_parent_and_recipe(self):
        fits={f't1-s{s}':dict(path=str(s),final=dict(sha256='hash'+str(s))) for s in (42,43,44)}
        for a in (m.positions(fits),m.crossed(fits)):
            for job in a['jobs']:
                for spec in job['runs']:
                    fits[spec['name']]=dict(spec=spec,final=dict(step=96))
        for s in (43,44):
            rep=rd.main_replications(fits,s)
            self.assertEqual(len(rep['jobs']),8)
            self.assertEqual(sum(len(j['runs']) for j in rep['jobs']),28)
            for job in rep['jobs']:
                for row in job['runs']:
                    old=fits[row['name'][:-2]+'42']['spec']
                    self.assertEqual(row,dict(old,seed=s,name=row['name'],parent=str(s),
                                             parent_sha256='hash'+str(s)))
        with self.assertRaisesRegex(RuntimeError,'separate rotary'):
            rd.matched(fits,[['t2-k64-p2_coords-s42','t2-k64-p4_coords-s42']],43,'test')
        fits['t2-k16-p2_coords-s42']['spec']['parent']='unverified'
        with self.assertRaisesRegex(RuntimeError,'wrong parent'):
            rd.main_replications(fits,43)
