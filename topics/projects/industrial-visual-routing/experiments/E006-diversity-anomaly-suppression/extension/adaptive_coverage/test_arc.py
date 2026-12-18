import unittest
import numpy as np
import arc_data as t


class Cases(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(t.ACTIONS),800)
        self.assertEqual(len(t.SETTINGS),912)
        self.assertEqual(len(t.ACTIONS)*len(t.SETTINGS)*16400,11965440000)
        self.assertEqual(list(range(800)),[i for a,b in t.CHUNKS for i in range(a,b)])
        self.assertEqual(t.project.__globals__['COLUMNS'],t.COLUMNS)
        self.assertNotEqual(t.COLUMNS,t.rg.COLUMNS)
        self.assertTrue(np.array_equal(t.block.__globals__['ARMS'],t.CHOICES))
        self.assertEqual(t.rg.project.__globals__['COLUMNS'],t.rg.COLUMNS)

    def test_grid(self):
        for c in t.CODES:
            x=[r['threshold']for r in t.GRID if r['rule']=='pooled'and r['code']==c]
            self.assertEqual(len(x),35)
            self.assertTrue(np.all(np.diff(x)>0))
        self.assertEqual(sum(r['rule']=='prior'for r in t.GRID),6)

    def test_routes(self):
        labels=t.labels()
        for i,r in enumerate(labels):
            self.assertEqual(r['line'],i)
            self.assertEqual(labels[r['reverse']]['reverse'],i)
            self.assertEqual(r['low'],labels[r['W2']]['other'])
            self.assertEqual([labels[r[k]]['other']for k in ('ST','A5','D3')],list(t.BKG[-3:]))
            self.assertEqual((r['concentrated'],r['diffuse']),t.VIRTUAL[t.CHOICES[i,1]-len(t.LOW)])

    def test_examples(self):
        self.assertEqual([a[0]for a in t.anchors()],[k for k,g,z in t.WITNESS])


if __name__=='__main__':
    unittest.main()
