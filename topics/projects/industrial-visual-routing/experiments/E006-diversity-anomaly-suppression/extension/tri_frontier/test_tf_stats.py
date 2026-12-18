import unittest
import numpy as np
import tf_stats as t


class Stats(unittest.TestCase):
    def test_ties(self):
        a=np.array([[1200,1100,999],[1000,1400,1000],[1600,1000,1500],[1400,1400,1600]])
        r,j=t.ranking(a,np.arange(3))
        self.assertEqual(j.tolist(),[1,2])
        self.assertEqual((r['above_half'],r['at_least_half'],r['minimum_best']),(0,2,1000))
        self.assertEqual(t.ranking(a,np.arange(4))[0]['above_half'],1)

    def test_membership(self):
        sample=[dict(membership=5),dict(membership=6)]
        x=list(t.groups(sample))
        self.assertEqual([k[-1].tolist()for k in x[:4]],[[0,1],[0],[1],[0,1]])

    def test_switch(self):
        a={k:np.zeros((5,25))for k in t.METRICS}
        a['micro_tp'][1:,24]=2
        a['micro_tp'][2,1]=2
        a['fp'][3,24]=1
        a['auroc'][4,7]=.01
        a['ap'][1:3,24]=.3
        a['ap'][1,9]=.3
        for d in t.DS:
            x,total=t.rivals(d,a)
            self.assertEqual(total[24],1)
            self.assertTrue((total[:24]==0).all())
            self.assertEqual(x[24,0],2 if d==t.K else 3)
            ref=t.cp.basic(d,range(25),a)
            np.testing.assert_array_equal(total,ref['best24'])

if __name__=='__main__':
    unittest.main()
