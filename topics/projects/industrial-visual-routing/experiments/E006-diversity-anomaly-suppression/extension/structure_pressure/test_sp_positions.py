import unittest
import numpy as np
from sp_positions import encode_routes


class Paths(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(17)
        for n in (5,8,27,119):
            risk=rng.integers(0,5,size=(3,n))
            cp=rng.integers(0,5,size=(2,n))
            loc=np.zeros((800,7),np.int32)
            loc[:,2:5]=rng.integers(0,[3,2,2],size=(len(loc),3))
            values=rng.integers(0,6,size=(len(loc),2))
            slot,owner,keys,masks=encode_routes(loc,values,risk,cp)
            observed=np.unpackbits(masks,axis=2)[:,:,:n]
            truth={}
            for i,row in enumerate(loc):
                k=slot[i]
                self.assertEqual(keys[k],row[4])
                high=risk[row[2]]>=values[i,0]
                up=high&(cp[row[3]]>=values[i,1])
                np.testing.assert_array_equal(observed[k],np.stack((high,up)))
                name=(row[4],tuple(high),tuple(up))
                self.assertEqual(truth.setdefault(name,i),owner[k])
            self.assertEqual(len(truth),len(owner))


if __name__=='__main__':
    unittest.main()
