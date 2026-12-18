import unittest
import numpy as np
import lb_run as lb


class Grid(unittest.TestCase):
    def test_assignment(self):
        x=np.arange(lb.N*7).reshape(lb.N,7)
        gate=np.array([1,1,0,1,2,0,0])
        q=lb.matrix(x,gate,lb.ACTIONS)
        np.testing.assert_array_equal(q,x[lb.ACTIONS[:,gate],np.arange(7)])

    def test_rows(self):
        self.assertEqual(lb.NAMES[lb.INDEX[4,'ZO']],'D1_neighbors_10')
        self.assertTrue(set(lb.NAMES)<=set(lb.ts.IDS))
        centers=[dict(cell=k,t=.1)for k in lb.CODES]
        old=[dict(pattern=''.join(map(str,x)),column=i,cell=k)
             for k in lb.CODES for i,x in enumerate(lb.product(lb.LAM,repeat=3))]
        a=lb.grid_rows(centers,old)
        self.assertEqual(sum(x['common']for x in a),540)
        self.assertEqual(sum(x['pattern']=='248'for x in a),500)
        for i,r in enumerate(a):
            self.assertEqual(a[r['flip']]['flip'],i)
            self.assertEqual(a[r['all_B']]['upper'],r['other'])
            self.assertEqual(r['cell'],a[r['all_U']]['cell'])

    def test_dedup(self):
        rng=np.random.default_rng(9)
        q=rng.normal(size=(27,5))
        q[24]=q[26]=q[0]
        a,b,_=lb.tf.coalesce(q,q)
        self.assertEqual(len(a),26)
        self.assertEqual(b.tolist(),[24,25,24])

if __name__=='__main__':
    unittest.main()
