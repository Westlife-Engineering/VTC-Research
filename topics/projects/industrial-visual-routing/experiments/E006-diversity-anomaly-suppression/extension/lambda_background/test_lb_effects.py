import unittest
import numpy as np
import lb_effects as e


class Effects(unittest.TestCase):
    def test_metrics(self):
        x=np.zeros((1,3,2,4,3,3,4),np.int32)
        x[0,0,1,3,1,1,2]=2
        x[0,0,1,0,2,1,0]=1
        a,b,c=e.metrics(dict(counts=x),0)
        self.assertEqual(b[0,1,3,1],1)
        self.assertEqual(c[0,1].tolist(),[0,2,-1])
        self.assertEqual(a.shape,(3,2,4,3))

    def test_assigned(self):
        def make(id,pattern,background,upper):
            return dict(cell='cp',pattern=pattern,background=background,upper=upper,other='B',
                        low='A',all_B='3')
        rows=[make(i,p,b,u)for i,(p,b,u)in enumerate([('248','x','v'),('288','x','u'),
             ('228','x','s'),('288','y','B')])]
        self.assertEqual(e.list_pairs(rows).tolist(),[[0,1,2,3]])
        rows[-1]['low']='B'
        with self.assertRaises(ValueError):
            e.list_pairs(rows)

if __name__=='__main__':
    unittest.main()
