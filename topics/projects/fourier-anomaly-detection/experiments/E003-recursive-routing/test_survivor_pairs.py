import unittest

import numpy as np
import survivor_pairs as sp


class Controls(unittest.TestCase):
    def test_peaks(self):
        d=np.zeros((3,4,576),np.float32)
        d[:,2]=2
        d[0,0,:2]=1
        d[0,1,1]=1
        d[0,3,100]=2
        self.assertEqual(sp.score(d)[0].tolist(),[2.,4.,1.])
        self.assertEqual(sp.score(d[1]).tolist(),[0.,0.,0.])
        self.assertEqual(sp.numerators(sp.score(d),sp.score(d[0])),[2,2,2])
        self.assertEqual(sp.numerators(sp.score(d),sp.score(d[1])),[4,4,4])

    def test_pairing(self):
        data=[dict(id=str(i),dataset="any",product=str(i%3),role="A" if i%2 else "calibration") for i in range(120)]
        obs={str(i):(str(i),[i%9+1,2,i%5+1]) for i in range(120)}
        a,b,c=sp.assign(data,obs)
        self.assertEqual((a,b,c),sp.assign(data[::-1],obs))
        self.assertEqual(len(c),6)
        self.assertTrue(all(x["b2_changed"]==0 for x in c))
        for r in b:
            i,j=map(int,(r["id"],r["donor"]))
            self.assertEqual(i%6,j%6)
            self.assertEqual(a[r["product"]][r["visual"]],obs[str(j)][1])
        obs["3"]=obs["0"]
        with self.assertRaises(ValueError):
            sp.assign(data,obs)


if __name__=="__main__":
    unittest.main()
