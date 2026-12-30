"""Synthetic CPU checks for the diagnostic only. No run data."""
from itertools import product
import json
import unittest

import numpy as np

from e002 import inc_isolate_stats as iso
from e002.inc_stats import weighted


def sample(n=4):
    rows, origin, pairs, base, ad, folds = [], [], {}, {}, {}, {}
    for j in range(n):
        i, name = str(j), str(min(j,17))
        p = dict(product=name, camera="C1", batch="b", support={"R1":"a", "R2":"b"},
                 normal={"view_id":i+"n"}, visible={"view_id":i+"v"})
        pairs[i] = p
        for s in iso.SUPPORTS:
            base[s,i] = dict(product=name, bin="tiny" if j%2 else "large", code="QS" if j==0 else "other",
                             scores={k:(1,0) for k in ("ad","m28","mfull","f28","ffull")} | {"g16":(1,1)})
            ad[s,i] = "Yes","No"
            folds[s,name] = dict(stats={k:dict(mean=[0,1],sd=[1,1]) for k in ("f28","ffull")},
                                 cuts={k:1 for k in ("m28","mfull","g16","f28","ffull")})
        for s, a, r, c in product(iso.SUPPORTS, iso.ROUTES, iso.ROLES, iso.CELLS):
            v = r == "visible"
            # One rank tie only in native t, plus a negative N change in p.
            yes = v and not (c == "t" and j == 0 and a != "ad")
            m = int(yes) - int(not v and c == "p" and j == 1)
            q = 12 if a == "all28" else 576 if c == "00" else 32
            pred = "Yes" if yes else "No"
            z = dict(pair_id=i, support=s, support_view_id=p["support"][s], product=name,
                     role=r, batch="b", camera="C1", view_id=p[r]["view_id"], route=a, cell=c,
                     rows_query=q, rows_ref=16 if a=="all28" else 576, m=m, g16=1 if a!="ad" else "",
                     pred=pred, library=pred, strict=pred, period=pred, yes=int(yes), tie=0, changed_tie=0,
                     invalid=0, truth="Yes" if v else "No")
            if c == "00":
                origin.append(z)
            else:
                rows.append(dict(z, bin=base[s,i]["bin"], code=base[s,i]["code"],
                                 query_cells=json.dumps(list(range(q)))))
    return rows, origin, pairs, base, ad, folds


class IsolateStatsTests(unittest.TestCase):
    def test_complete_grid_ties_gates_and_cross(self):
        rows, origin, pairs, base, ad, folds = sample()
        ids, data = iso.index(rows[::-1], origin, pairs, base)
        tabs = iso.aggregate(ids, data, base, ad, folds, draws=50)
        main = {(z["route"],z["metric"],z["term"]):z for z in tabs["main"]
                if z["support"] == "R1" and z["subset"] == "all"}
        self.assertEqual(main["all28","m_rank","t"]["count"],3)
        self.assertEqual(main["full","m_rank_tie","t"]["count"],1)
        self.assertEqual(main["full","f_rank","p-t"]["value"],.25)
        self.assertEqual(main["full","m_C","p-00"]["value"],-.125)
        self.assertEqual(main["full","m_D","p-00"]["value"],.25)
        for k in ("m","f","g16"):
            self.assertEqual(main["full","V_gate_"+k,"00"]["count"],0)
        self.assertEqual(main["ad-full","V_yes","t"]["value"],.25)
        self.assertEqual(main["ad-full","m_rank","net"]["value"],-.25)
        self.assertEqual(main["ad-full","m_rank","t"]["add"],1)
        self.assertEqual(main["ad-full","m_rank","t"]["lost"],0)
        self.assertNotIn(("ad-full","m_D","t"), main)
        self.assertNotIn(("ad","V_gate_m","t"), main)
        self.assertTrue(all(z["selection_equal"]==4 for z in tabs["dose"]))
        self.assertEqual(len(tabs["cases"]),144)
        self.assertEqual({z["query_min"] for z in tabs["answers"]},{12,32,576})
        self.assertEqual({z["n"] for z in tabs["main"] if z["subset"]=="QS"}, {1})

    def test_wrong_pair_and_domain_rejected(self):
        rows, origin, pairs, base, *_ = sample()
        full = next(z for z in rows if z["route"] == "full")
        for bad in (rows[:-1], rows+[rows[-1]],
                    [dict(rows[0],truth="No")]+rows[1:],
                    [dict(rows[0],support_view_id="b")]+rows[1:],
                    [dict(rows[0],g16=2)]+rows[1:],
                    [dict(rows[0],query_cells=json.dumps([0]*12))]+rows[1:],
                    [dict(rows[0],query_cells=json.dumps(list(range(24,36))))]+rows[1:],
                    [dict(z,query_cells=json.dumps(list(range(1,33)))) if z is full else z for z in rows]):
            with self.assertRaises(ValueError):
                iso.index(bad, origin, pairs, base)

    def test_original_endpoint_drift(self):
        rows, origin, pairs, base, ad, folds = sample()
        origin[0]["m"] = 2
        ids, data = iso.index(rows, origin, pairs, base)
        with self.assertRaisesRegex(ValueError, "00 drift"):
            iso.aggregate(ids, data, base, ad, folds, draws=20)

    def test_unequal_sizes_and_shared_draws(self):
        group = np.array([0,0,0,1,2])
        x = np.array([[0,0,1,0,1,0], [0,0,0,1,1,0], [0,0,0,1,0,1],
                      [1,1,1,1,1,1], [1,1,0,1,1,0]], dtype=bool)
        weights = iso.bootstrap(3,100,42)[1:]
        result = {z["term"]:z for z in iso.estimates(x,group,weights)}
        pt = result["p-t"]
        self.assertEqual((pt["add"],pt["lost"],pt["value"]), (3,1,.4))
        v = x.astype(int)
        net = v[:,3]-v[:,2]-v[:,5]+v[:,4]
        draws = weighted(net,group,weights)
        np.testing.assert_allclose(np.quantile(draws,[.025,.975]), [result["net"][k] for k in ("lo","hi")])
        self.assertEqual(result["net"]["value"], net.mean())
        self.assertEqual(next(iso.estimates(x[:3],group[:3],weights))["draws"], int((weights[:,0]>0).sum()))

    def test_two_separate_both_support_checks(self):
        def gate(t=.6, lo=.51, net=.01, pt=.05, lower=.001):
            rows = []
            for s in iso.SUPPORTS:
                for k,v,l in (("t",t,lo),("p-t",pt,lower),("rp-rt",pt-net,0),("net",net,-.1)):
                    rows.append(dict(route="all28", metric="m_rank", subset="all", term=k, support=s,
                                     value=v if s=="R2" else 1, lo=l if s=="R2" else .8))
            d = iso.primary(rows)
            return d["check_residual"], d["check_cross_window"]
        self.assertEqual(gate(), (True,True))
        self.assertEqual(gate(lo=.5), (False,True))
        self.assertEqual(gate(t=.59, net=0), (False,False))
        self.assertEqual(gate(pt=.049), (True,False))
        self.assertEqual(gate(lower=0), (True,False))


if __name__ == "__main__":
    unittest.main()
