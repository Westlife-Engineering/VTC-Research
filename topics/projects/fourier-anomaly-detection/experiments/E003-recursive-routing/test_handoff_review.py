"""D96 product-level checks with a synthetic group structure and a known boundary."""
import unittest

import numpy as np

import handoff_review as hr
import paired as p


def case(first, second):
    # Disjoint sets: eight queries, forty calibration samples and an auxiliary 32-image reference.
    data = {name:first for name in (*hr.CUES,*hr.READS)}
    data[hr.P] = second
    sup = {name:np.arange(32,dtype=float) for name in hr.CUES}
    samples = [dict(dataset="synthetic",product="product",id=str(i),group_id=str(i),
                    label=int(i in (1,2,3,5)),tiny=i in (1,2)) for i in range(48)]
    ra,rc = [np.random.default_rng(seed) for seed in np.random.SeedSequence(42).spawn(2)]
    return hr.score_product(samples,data,sup,np.arange(8),np.arange(8,48),np.arange(48)<4,ra,rc)


class WholeProduct(unittest.TestCase):
    def test_frozen_band(self):
        first = np.r_[[-1,29,29,32,32,30,28,27],np.arange(36)*.5,29,30,31,32]
        second = first.copy()
        second[1:3] = 40.
        second[3:5] = -40.
        result, decisions, notes, cuts = case(first,second)
        self.assertEqual(set(result),set(hr.CUES)|set(hr.READS)|set(hr.RULES))
        self.assertEqual(cuts["pkb_p61"]["bucket"],1)
        self.assertEqual(cuts["pkb_p61"]["threshold"],30.)
        self.assertEqual(cuts["pkb_p61"]["cal_above"],2)
        np.testing.assert_equal(decisions["pkb_p61"],[0,1,1,1,1,0,0,0])
        self.assertEqual(result["pkb_p61"][0][0,:3].tolist(),[2,3,1])
        observed = {(r["arm"],r["size"]):r for r in notes["transitions"]}
        self.assertEqual(observed["pkb_p61","tiny"]["rescued"],2)
        self.assertEqual(observed["pkb_uniform","all"]["match_change"],0)
        self.assertEqual(observed["pkb_uniform","all"]["rescued"],0)
        self.assertEqual(sum(r["calls"] for r in notes["cost"] if
                             r["arm"]=="pkb_p61" and r["size"]=="all"),3)
        oracle = next(r for r in notes["bounds"] if r["arm"]=="PKB_p")
        self.assertEqual(oracle["min_fp"],1)
        self.assertEqual(oracle["max_tp"],4)

    def test_unchanged_auc_on_inactive_product(self):
        first = np.r_[[29,31,31,27,32,30,28,26],np.arange(40)*.5]
        result, decisions, notes, cuts = case(first,-first)
        self.assertEqual(cuts["pkb_p61"]["bucket"],0)
        self.assertEqual(cuts["pkb_p61"]["active_boot"],0)
        np.testing.assert_equal(result["pkb_p61"][0],result["PKB_p"][0])
        np.testing.assert_equal(decisions["pkb_p61"],decisions["PKB_p"])
        self.assertTrue(all(r["calls"]==0 for r in notes["cost"]))
        self.assertEqual(result["PKB_p"][0].shape,(p.BASE,4))


if __name__=="__main__":
    unittest.main()
