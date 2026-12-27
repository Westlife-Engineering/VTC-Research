"""Bootstrap draws must stay paired across both arms and all four phase comparisons."""
import unittest
import numpy as np
import phase_inference as ph


class PhaseTests(unittest.TestCase):
    def test_draws(self):
        x=np.array([[2.,5.,6.,7.],[1.,3.,5.,7.],[5.,2.,6.,3.]])[:,:,None]
        y=x[:,::-1]
        np.testing.assert_array_equal(ph.matched(x,y),np.zeros((3,1)))
        np.testing.assert_array_equal(ph.matched(x+np.arange(3)[:,None,None],y),np.arange(3)[:,None])
        with self.assertRaises(ValueError):ph.matched(x[:,:3],y[:,:3])

    def test_four_fixed_thresholds(self):
        arms=list(ph.C+ph.D+ph.REFS)[::-1]
        pairs=[(x,y) for a,b in ph.CHECKS for x,y in zip(ph.NAMES[a],ph.NAMES[b],strict=True)][::-1]
        design=dict(arms=arms,pairs=list(map(list,pairs)))
        data=np.zeros((7,len(arms)+len(pairs),4))
        for k,x in enumerate(ph.D):
            data[:,arms.index(x),:]=1+k
            data[:,arms.index(ph.C[k]),:]=k
            data[:,len(arms)+pairs.index((x,ph.C[k])),:]=k-2
        z=list(ph.contrasts(data,design))
        self.assertEqual(len(z),9)
        a,b,_,_,eff,fixed=z[0]
        self.assertEqual((a,b),("D","C"))
        np.testing.assert_array_equal(eff,np.ones((7,4,3)))
        np.testing.assert_array_equal(fixed,-2*np.ones((7,4,3)))

    def test_studies(self):
        for x,side in (("51","D"),("56","W"),("62","D")):
            score,source,other,arms,pairs=ph.family("D"+x+"p")
            self.assertEqual((score,source,other),("S"+x,"G"+x,side))
            self.assertEqual(pairs[0],(side,"C"))
            for b in ("C",side):
                self.assertEqual(arms[b],tuple(f"r{x}_{b.lower()}{i}" for i in range(4)))
            self.assertEqual(len(pairs),9)
            for r in ph.REFS:self.assertEqual(arms[r],4*(r,))
        with self.assertRaises(ValueError):ph.family("D63")

    def test_cancellation(self):
        alarms={(a,a):np.zeros(3,dtype=bool) for a in ph.C+ph.D}
        alarms[ph.C[0],ph.C[0]][0]=True
        alarms[ph.D[0],ph.D[0]][1]=True
        alarms[ph.D[1],ph.D[1]][2]=True
        parts=[dict(alarms=alarms,masks=[np.ones(3,dtype=bool)],
                    rows=[dict(group_id=g) for g in (2,2,3)])]
        self.assertEqual(ph.changes(parts,"D","C",0),
                         dict(images_different=3,groups_with_image_change=2,groups_nonzero=1))


if __name__=="__main__":unittest.main()
