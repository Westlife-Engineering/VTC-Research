import itertools
import unittest
import numpy as np
from reexpand.cutoffs import reroll


class RandomDonors(unittest.TestCase):
    def test_conditional_subsets(self):
        # Same / different, disjoint ranges and ties with query.
        data=np.array([[1,3],[1,1],[2,4],[5,0],[4,4],[2,0]])
        scores=np.arange(10).reshape(5,2)
        m=len(data)
        for k in range(m+1):
            choices=[]
            for take in itertools.combinations(range(m),k):
                z=np.isin(np.arange(m),take).astype(int)
                choices.append(data[np.arange(m),z])
            for t in (1,4,m):
                groups=np.array(list(itertools.combinations(range(m),t)))
                for r in (1, min(2,t),t):
                    cuts=np.sort(np.stack(choices)[:,groups],axis=-1)[:,:,-r]
                    actual=(scores[:,:,None]>cuts.ravel()).mean(-1)
                    np.testing.assert_allclose(actual,reroll(scores,data,k,t,r),atol=1.e-15)


if __name__=="__main__":
    unittest.main()
