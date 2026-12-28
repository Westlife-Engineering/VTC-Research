"""A14c synthetic tests. No development, training or holdout files."""
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lt import tail_alarm as ta


def item(score,alarm=0,hit=1,strict=0):
    return dict(vis_score=score,vis_alarm=alarm,singles=alarm*hit,type_hit=1,loc_hit=hit,
                type_strict=strict,loc_strict=1,joint_strict=strict)


def example(ks):
    panels = {tag:[dict(category=c, visibility=state) for state in ta.METRICS for c in "ABC"]
              for tag in ("dev1","dev2")}
    obs = {}
    for k,s,a,m,r in product(ks,ta.SEEDS,ta.NETS,ta.MODES,ta.ROUTES):
        # Distinct natural scales: only one seed has any positive visible margins
        # at the selected operating point. Other seeds compress scores into a tie.
        shift = {42:100,17:0,2026:-100}[s]
        yes = k==16 and s==42 and m=="tail_cosine" and r=="wide"
        obs[k,s,a,m,r] = [item(shift+int(yes and i<3),int(yes and i<3)) for i in range(9)]*2
    return panels,obs


class TailAlarm(TestCase):
    def test_boundary_group_shared_fraction_and_joint(self):
        y = np.array(["normal"]*6 + ["visible"]*3 + ["invisible"])
        seq = [item(s) for s in (8,7,7,6,3,1,7,9,2,7)]
        seq[7] = item(9,1,0,1)
        w = np.ones((1,len(y)),dtype=int)
        x,meta = ta.outcomes(y,seq,w)
        self.assertEqual(meta,dict(boundary=7,tie_fraction=.1,normal_above=1,normal_tied=2))
        np.testing.assert_allclose(x["rank_recall"],[[.1,1,0]])
        np.testing.assert_allclose(x["rank_invisible_fpr"],[[.1]])
        np.testing.assert_allclose(x["rank_alarm_and_both_hit"],[[.1,0,0]])
        np.testing.assert_allclose(x["native_singles"],[[0,0,0]])
        np.testing.assert_allclose(x["joint_strict"],[[0,1,0]])
        self.assertAlmostEqual(ta.rates(y,w,x)["rank_alarm_and_both_hit"][0][0],.1/3)

    def test_boundary_recomputed_per_draw(self):
        y = np.array(["normal","normal","visible","invisible"])
        w = np.array([[1,1,1,1],[2,0,2,0],[0,2,0,2]])
        x,_ = ta.outcomes(y,[item(s) for s in (3,1,2,2)],w)
        np.testing.assert_allclose(x["rank_recall"][:,0],[0,0,1])
        np.testing.assert_allclose(ta.rates(y,w,x)["rank_normal_fpr"][0],.2)

    def test_product_weights_retain_unequal_counts(self):
        w = ta.blocks(np.array(["x","x","x","y"]),64)
        self.assertTrue((w[:,0]==w[:,2]).all())
        self.assertTrue((w[:,0]+w[:,3]==2).all())
        self.assertEqual(set(w.sum(axis=1)),{2,4,6})

    def test_contrasts_and_per_seed_thresholds(self):
        ks = (16,64)
        tables = ta.analyze(*example(ks),ks,draws=32)
        self.assertEqual(len(tables["primary"]),10)
        for row in tables["primary"]:
            expected = 0 if row["fixed"] in ("base","div") else .8/3
            self.assertAlmostEqual(row["delta"],expected)
            self.assertAlmostEqual(row["lo"],expected)
            self.assertAlmostEqual(row["hi"],expected)
            self.assertEqual(row["n"],6)
            self.assertIsNone(row["up"])
        for row in tables["effects"]:
            if row["k"]==64:
                self.assertEqual(row["delta"],0)
            elif row["metric"]=="native_singles" and row["seed"]==42 and row["fixed"]=="wide":
                self.assertEqual((row["up"],row["down"]),(row["n"],0))

    def test_fail_closed(self):
        ks = (16,)
        panels,obs = example(ks)
        key = next(iter(obs))
        obs[key][0]["singles"] = 1
        with self.assertRaisesRegex(ValueError,"native or strict"):
            ta.analyze(panels,obs,ks,draws=8)
        del obs[key]
        with self.assertRaisesRegex(ValueError,"unpaired"):
            ta.analyze(panels,obs,ks,draws=8)

    def test_receipts_and_replay(self):
        anchor = dict(budgets=[16],a9_sha256="a",a14_sha256="b",definitions={},source={})
        with patch.object(ta,"receipt",side_effect=[anchor,dict(anchor,budgets=[64],a14_sha256="c")]):
            with self.assertRaisesRegex(ValueError,"different A14b"):
                ta.accepted("both","extra","hash")
        with self.assertRaisesRegex(ValueError,"replay"):
            ta.replay({"primary":[dict(n=2)]},{"outputs":{"primary.csv":"wrong"}})
