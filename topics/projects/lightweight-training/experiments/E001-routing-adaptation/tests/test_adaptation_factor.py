import unittest

import numpy as np

from lt import adaptation_factor as a
from lt.score_io import NONE


def arm_keys():
    return [(tag,"wide16" if k==16 else test)
            for _,k,tag,routes in a.JOBS for test in routes]


def changes(pair):
    return pair[1]-pair[0]


class AdaptationFactor(unittest.TestCase):
    def test_interaction_sign_and_decomposition(self):
        arms = arm_keys()
        self.assertEqual(len(set(arms)),len(arms))
        values = {k:0. for k in arms}
        values.update({("none","wide"):.3,("none","full"):.4,("wide","wide"):.6,
                       ("full","full"):.5,("full","wide"):.45,("wide","full"):.41})
        args = np.array([values[k] for k in arms])
        v = a.components(args,arms,"wide")
        self.assertAlmostEqual(changes(v["interaction"]),.2)
        self.assertAlmostEqual(changes(v["specialize"]),.15)
        self.assertAlmostEqual(changes(v["full_fixed"]),.05)
        self.assertAlmostEqual(changes(v["match_training"]),.24)
        self.assertIn("match_training",a.components(args,arms,"wide16"))
        self.assertIn(("wide16","full"),arms)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(17,3,len(arms)))
        for tag in ("wide16","wide","div"):
            v = a.components(x,arms,tag)
            np.testing.assert_allclose(changes(v["interaction"]),changes(v["specialize"])+changes(v["full_fixed"]))
            np.testing.assert_allclose(changes(v["interaction"]),changes(v["adapt_compressed"])-changes(v["adapt_full"]))

    def test_shared_product_draws(self):
        arms = arm_keys()
        data = np.zeros((4,1,len(arms)))
        data[:,0,arms.index(("wide","wide"))] = [1,1,1,0]
        data[:,0,arms.index(("none","wide"))] = [0,0,0,1]
        stats = list(a.estimate(data,arms,["hit"],list("aaab"),500,1,{}))
        item, = [v for v in stats if v["route"]=="wide" and v["effect"]=="interaction"]
        self.assertEqual((item["delta"],item["up"],item["down"],item["lo"],item["hi"]),(.5,3,1,-1.,1.))

    def test_auroc_recomputed(self):
        arms = arm_keys()
        data = np.zeros((4,1,len(arms)))
        data[:,0,arms.index(("wide16","wide16"))] = [1,0,1,0]
        stats = list(a.estimate(data,arms,["auc"],list("aabb"),50,42,{},[True,False,True,False]))
        item, = [v for v in stats if v["route"]=="wide16" and v["effect"]=="interaction"]
        self.assertEqual((item["delta"],item["lo"],item["hi"],item["up"]),(.5,.5,.5,None))

    def test_true_joint_tie(self):
        q,arm = {},{}
        for f,menu in dict(vis=["Yes","No"],loc=["upper-left","upper-right",NONE],
                           type=["AK","QS",NONE],binding=["AK@upper-left",NONE]).items():
            letters = list("ABC"[:len(menu)])
            q[f] = dict(letters=letters,target=0,answer="A",option_ids=dict(zip(letters,menu)),question_id=f)
            arm[f] = dict(option_order=menu,logits=[2.,1.,0.][:len(menu)],pred="A")
        r = dict(questions=q,visibility="visible")
        arm["loc"]["logits"] = [2.,2.,0.]
        item = a.outcome(r,arm)
        self.assertTrue(item["singles"] and item["joint_actual"])
        self.assertFalse(item["joint_strict"])
        self.assertEqual(item["joint_fractional"],.5)

    def test_train_dev_isolation(self):
        train = [dict(group_id="a",image_sha256="1",support_sha256s=["2"])]
        dev = [dict(group_id="b",image_sha256="3",support_sha256s=["4"])]
        self.assertEqual(a.independent(train,dev),[1]*4)
        for k,v in (("image_sha256","2"),("group_id","a"),("support_sha256s",["1"])):
            with self.assertRaises(ValueError):
                a.independent(train,[{**dev[0],k:v}])


if __name__=="__main__":
    unittest.main()
