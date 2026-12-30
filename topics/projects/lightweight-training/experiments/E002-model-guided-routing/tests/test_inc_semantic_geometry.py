import unittest

import numpy as np

from e002.inc_semantic_geometry import as_pairs, contrast, design, indices, similarity


class SemanticGeometryTest(unittest.TestCase):
    def test_code_orientation_and_area(self):
        items = [dict(product=p,camera="C1",A=a,B=b,left=x,right=y,equal_bin=1)
                 for p,a,b,x,y in (("p","QS","ZW","1","2"),("q","ZW","QS","3","4"),
                                    ("p","ZW","QS","5","6"))]
        edges,matches = design(items,dict(zip("123456",[1,2,2,3,5,8])))
        self.assertEqual(len(matches),2)
        self.assertEqual(edges[1]["left"],"4")
        self.assertEqual([z["area_opposed"] for z in matches],[1,0])
        self.assertTrue(all(z["no_QS_ZW"]==0 for z in matches))

    def test_zero_and_direction(self):
        x = np.array([[2.,1.],[3.,5.],[0.,0.],[1.,4.]])
        m = similarity(x,[0,2,1,3],[1,3,0,3],np.array([0,0,0]),np.array([1,2,3]))
        np.testing.assert_allclose(m,[[1,1,0],[-1,0,0],[0,.5,1]],atol=1e-9)

    def test_weighting(self):
        # The two equally weighted codes of p-q receive the same weight despite duplication.
        data = [dict(p=p,q=q,labels=k,all=1)
                for p,q,k in (("p","q","a"),("p","q","a"),("p","q","b"),("p","r","a"),("q","r","c"))]
        ix = indices(data,"all",["p","q","r"],np.array([[1,1,1],[0,2,1],[1,2,1]]))
        means = as_pairs(np.array([1.,1.,0.,1.,0.]),ix)
        np.testing.assert_allclose(means,[.5,1.,0.])
        np.testing.assert_allclose(ix[3]@means,[.5,0.,.4])
        np.testing.assert_allclose(ix[4]@means,[0.,1.,.5])

    def test_subtract_controls_within_model(self):
        value = np.zeros((10,2,2,3))
        value[:,0,:,0] = [.5,.2]
        value[:,1,:,0] = [.4,.3]
        labels,v = contrast(value)
        np.testing.assert_allclose(v[:,labels.index(("ad-qwen","V-N"))],.2)


if __name__=="__main__":
    unittest.main()
