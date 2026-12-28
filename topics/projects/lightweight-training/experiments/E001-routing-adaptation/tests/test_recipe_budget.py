import unittest
import numpy as np

from lt import recipe_budget as budget


class Budget(unittest.TestCase):
    def test_sign_and_pairing(self):
        shifts=np.array([-1.,0.,1.,0.])
        vals={(m,k,r):shifts+k+(r=="wide")*.5 for m in budget.rd.FIXED
              for k in (16,64) for r in ("wide","div")}
        vals["tail_cosine",16,"wide"]+=np.array([.1,.2,.3,.4])
        contrasts={(m,e):b-a for m,e,a,b in budget.contrasts(vals)}
        np.testing.assert_allclose(contrasts["base","gap"],0)
        np.testing.assert_allclose(contrasts["tail_cosine","change"],[.1,.2,.3,.4])
        np.testing.assert_allclose(contrasts["fast","change"],0)

    def test_double_check(self):
        r=dict(panel="dev1",arch="m512",metric="singles",subset="visible",effect="change")
        rows=[dict(**r,reference="",policy="slow",k=str(k),delta=str(k*.001)) for k in (16,64)]
        budget.crosscheck([dict(**r,mode="slow",k64=.064,k16=.016)],rows)
        with self.assertRaises(ValueError):
            budget.crosscheck([dict(**r,mode="slow",k64=.016,k16=.064)],rows)
