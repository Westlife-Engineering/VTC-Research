"""CPU fixtures for O4. No model, archived predictions or run directory."""
from collections import defaultdict
from itertools import product
import unittest

import numpy as np

from e002 import inc_cycle_stats as o


def sample():
    p = dict(product="toy", camera="C3", batch="b", support={"R1":"a", "R2":"b"},
             visible={"view_id":"v"}, normal={"view_id":"n"})
    rows = []
    for s, a, role in product(o.SUPPORTS, o.ARMS, o.ROLES):
        view = p[role]["view_id"]
        positive = role == "visible"
        rows.append(dict(pair_id="i", support=s, arm=a, role=role, view_id=view,
            support_view_id=p["support"][s], question_id=view+"::binary", product="toy", camera="C3",
            batch="b", truth="Yes" if positive else "No", pred="No", library="No", period="No",
            strict="", yes=0, correct=int(not positive), invalid=0, tie=0, changed_tie=0,
            first_token=o.NO, library_token=o.NO, answer_sha256="a"*64, m=int(positive), g16=.25,
            logp_yes=-2+int(positive), logp_no=-2, rows_query=12, rows_ref=16))
    return rows, {"i":p}


class CycleStatsTests(unittest.TestCase):
    def test_key_coverage_and_binary_reading(self):
        rows, pairs = sample()
        d = o.index(reversed(rows), pairs)
        self.assertEqual(len(d), 32)
        for bad in (rows[1:], rows+[rows[-1]], *([dict(rows[0], **change)]+rows[1:] for change in (
                dict(m="nan"), dict(g16=.5), dict(rows_ref=17), dict(logp_no=0), dict(view_id="n"), dict(truth="No"), dict(support_view_id="b"),
                dict(first_token=o.YES), dict(correct=1), dict(arm="new")))):
            with self.assertRaises(ValueError):
                o.index(bad, pairs)
        rows[0].update(first_token=1, pred="", tie=1, changed_tie=1, invalid=1)
        d = o.index(rows, pairs)
        values, scores, flags = o.readings([[d["R1","F","i",r] for r in o.ROLES]])
        self.assertEqual(values.shape, (1,2,2))
        self.assertEqual((scores["D"][0],scores["C"][0]), (1,.5))
        self.assertTrue(flags["V_invalid"][0] and flags["N_correct"][0] and flags["N_strict_invalid"][0])
        self.assertFalse(flags["V_correct"][0] or flags["N_period_invalid"][0])

    def test_control_drift_despite_equal_margin(self):
        rows, pairs = sample()
        data = o.index(rows, pairs)
        z = data["R1", "mask", "i", "normal"]
        z["logp_yes"] = z["logp_no"] = -3
        info = o.numerics("R1", data, ["i"])
        self.assertEqual(info["m_changed"], 0)
        self.assertEqual(info["logp_yes_changed"], 1)
        self.assertEqual(info["logp_no_max_abs"], 1)

    def test_auc_strata_and_means_after_scoring(self):
        # V against both N within a product, but only paired items within each camera.
        m = np.array([[2., 2.], [1., 0.]])
        p = o.per_product(m, {}, np.array([0,0]), np.array(["a","b"]), np.array(["x","x"]))
        self.assertEqual(p["within_auc"][0], .625)
        self.assertEqual(p["camera_auc"][0], .75)
        self.assertEqual(p["batch_within_auc"][0], .625)
        arms = {a:dict(auc=o.auc(m)) for a in o.ARMS}
        other = np.array([[4.,-2.], [5.,-1.]])
        arms["RF"]["auc"] = o.auc(other)
        o.means(arms)
        self.assertEqual(arms["alternate"]["auc"], .8125)
        self.assertNotEqual(arms["alternate"]["auc"], o.auc((m+other)/2))
        self.assertEqual(arms["once"]["auc"], .625)
        t = o.changes(np.array([1,0,1,0]), np.array([0,1,1,0]))
        self.assertEqual((t["added"], t["lost"], t["both"], t["neither"]), (1,1,1,1))

    def test_refit_and_fixed_against_literal_product_repetition(self):
        # Different normal distributions by batch. Repeat whole products, excluding
        # every held copy from the other 17, and use only normal observations.
        rng = np.random.default_rng(19)
        ids = [str(i).zfill(3) for i in range(360)]
        names = np.array(["p"+str(j) for j in range(18)])
        groups = np.arange(360)%18
        batches = np.where(np.arange(360)<180, "one", "two")
        original = rng.normal(size=(360,2,2))
        original[batches=="two",:,0] += 5
        active = original.copy()
        active[:,:,0] += 1
        weights = o.bootstrap(18, 6, 42)
        for method, fixed in product(o.METHODS, (False, True)):
            train = original if fixed else active
            _, folds, counts = o.calibrate(ids, names, groups, batches, active, train, method, fixed, weights)
            self.assertEqual(len(folds), 36)
            for j, w in enumerate(weights):
                expected = np.zeros(4)
                for b, g in product(np.unique(batches), np.flatnonzero(w)):
                    held = active[(batches==b) & (groups==g)]
                    idx = np.flatnonzero((batches==b) & (groups!=g))
                    if not fixed:
                        idx = np.repeat(idx, w[groups[idx]])
                    donors = train[idx,1]
                    if method == "m":
                        scores, z = held[:,:,0], donors[:,0]
                    else:
                        mu, sd = donors.mean(0), donors.std(0)
                        scores, z = ((held-mu)/sd).sum(-1), ((donors-mu)/sd).sum(-1)
                    for t, slot in ((10,0), (5,2)):
                        cut = sorted(z, reverse=True)[len(z)*t//100]
                        expected[slot:slot+2] += w[g]*(scores>cut).sum(0)
                np.testing.assert_array_equal(counts[j], expected)
        # A cutoff tie is always negative. Only the visible scores are greater.
        active[:,1,0] = 0
        active[:,0,0] = 1
        _, _, counts = o.calibrate(ids,names,groups,batches,active,active,"m",False,weights)
        np.testing.assert_array_equal(counts, np.tile([360,0,360,0], (len(weights),1)))

    def test_arm_pairing_and_primary_decision(self):
        # Means and quantiles of paired contrasts must use shared draws. An
        # opposite orientation cannot silently substitute for a failed FR gate.
        tabs = defaultdict(list)
        for s in o.SUPPORTS:
            events = {a:{"batch_m_hit10":np.arange(360)<100, "batch_m_fp10":np.arange(360)<40}
                      for a in o.ARMS}
            for arm in ("FR","RF","cut","F14R14","R14F14"):
                events[arm]["batch_m_hit10"] = np.arange(360)<118
            blocks = {a:{k:x.reshape(18,20).mean(1) for k,x in cols.items()} for a,cols in events.items()}
            weights = o.bootstrap(18,50,42)
            samples = {}
            for a, block in blocks.items():
                block["within_auc"] = .5 + np.arange(18)/100
                if a in ("FR", "RF", "cut", "F14R14", "R14F14"):
                    block["within_auc"] += .02
                samples[a] = {k:weights@x/18 for k,x in block.items()}
            o.summarize(tabs, s, (range(360),range(18),np.arange(360)//20,None,None), events, blocks, samples)
            tabs["numerics"].append(dict(support=s,m_changed=int(s=="R2")))
        r = next(z for z in tabs["paired"] if z["arm"]=="alternate" and z["reference"]=="static"
                 and z["metric"]=="within_auc")
        np.testing.assert_allclose([r["contrast"],r["lo"],r["hi"]], .02)
        self.assertTrue(o.primary(tabs)["FR"])
        self.assertFalse(next(z for z in tabs["decision"] if z["arm"]=="cut" and z["support"]=="R2")["passed"])
        for row in tabs["main"]:
            if row["arm"]=="FR" and row["support"]=="R2":
                row["batch_m_fp10"] += 1
        tabs["decision"].clear()
        check = o.primary(tabs)
        self.assertFalse(check["FR"])
        self.assertTrue(check["RF"])
        self.assertFalse(check["cut"])
        tabs["decision"].clear()
        r["lo"] = 0
        self.assertFalse(o.primary(tabs)["RF"])


if __name__ == "__main__":
    unittest.main()
