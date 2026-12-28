"""A14 synthetic product clusters, transitions, attribution and receipt checks."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lt import tail_recheck as tr
from lt.records import new


def synthetic():
    states = ("normal","visible","visible","invisible")
    # Unequal product sizes catch accidental averaging over products or repeated seeds.
    rows = [dict(category=i,visibility=state) for i in range(4)
            for _ in range(i+1) for state in states]
    n = len(rows)
    w = tr.fc.product_matrix([r["category"] for r in rows],draws=70)
    data = {}
    for a,m,s in tr.CELLS:
        r = {field:np.zeros(n) for field in (*tr.MENU,*tr.NATIVE,"vis_score","joint_strict",
                                              "loc_strict","type_strict")}
        r["ce"][:] = 10
        if m=="tail_cosine":
            r["ce"] -= 1.
            if a=="t320":
                r["ce"] += (tr.SEEDS.index(s)-1)*.3 + np.array([row["category"] for row in rows])
        data[a,m,s] = r
    return data,rows,w


def select(items,**kw):
    row, = [r for r in items if all(r[k]==v for k,v in kw.items())]
    return row


class TailRecheck(unittest.TestCase):
    def test_pairing(self):
        data,rows,w = synthetic()
        endpoints,pairs = tr.paired(data,rows,w)
        expected = np.array([row["category"] for row in rows])
        key = dict(arch="interaction",metric="ce",subset="all")
        row = select(pairs,seed="mean",**key)
        self.assertEqual(row["n"],len(rows))
        self.assertAlmostEqual(row["delta"],expected.mean())
        self.assertAlmostEqual(row["seed_min"],expected.mean()-.3)
        self.assertAlmostEqual(row["seed_max"],expected.mean()+.3)
        np.testing.assert_allclose([row["lo"],row["hi"]],tr.fc.ci(w@expected))
        self.assertEqual(row["readout"],"menu")
        self.assertAlmostEqual(select(pairs,seed=42,**key)["delta"],expected.mean()-.3)
        self.assertEqual(select(endpoints,arch="m512",schedule="tail_cosine",subset="negative",
                                metric="type_ce",seed="mean")["n"],len(rows)//2)
        self.assertEqual(len(pairs),3*4*len(tr.SUBSETS)*(len(tr.MENU)+len(tr.NATIVE)))

    def test_transitions(self):
        data,rows,w = synthetic()
        # An opposite flip on the same item across seeds must retain both counts.
        data["m512","constant",42]["singles"][[1,2]] = 1
        data["m512","tail_cosine",17]["singles"][[1,5,6]] = 1
        data["m512","constant",2026]["vis_alarm"][1] = 1
        _,pairs = tr.paired(data,rows,w)
        key = dict(arch="m512",metric="singles",subset="visible")
        self.assertEqual(select(pairs,seed=42,**key)["down"],2)
        self.assertEqual(select(pairs,seed=17,**key)["up"],3)
        mean = select(pairs,seed="mean",**key)
        self.assertEqual(mean["readout"],"native")
        self.assertEqual(mean["up"],1)
        self.assertAlmostEqual(mean["down"],2/3)
        self.assertAlmostEqual(mean["delta"],(mean["up"]-mean["down"])/mean["n"])
        self.assertIsNone(select(pairs,arch="interaction",metric="singles",subset="all",seed="mean")["up"])
        summary = select(tr.tradeoffs(pairs),arch="m512",seed="mean")
        self.assertEqual(summary["ce_down_recall_down"],1)
        self.assertEqual(summary["positive_negative_ce_down"],1)
        self.assertAlmostEqual(summary["recall"],-1/(3*mean["n"]))

    def test_fail_closed(self):
        data,rows,w = synthetic()
        incomplete = dict(data)
        incomplete.pop(tr.CELLS[0])
        with self.assertRaisesRegex(ValueError,"panel"):
            tr.paired(incomplete,rows,w)
        with self.assertRaisesRegex(ValueError,"empty"):
            tr.paired(data,rows,np.eye(len(rows)))
        data[tr.CELLS[-1]]["ce"][0] = np.nan
        with self.assertRaisesRegex(ValueError,"metric"):
            tr.paired(data,rows,w)

    def test_accepted_only(self):
        key = ("t320","original",384,17)
        meta = dict(label="test-run",checkpoint_sha256="abc",parent="train")
        metric = dict(ce=.125,visible_singles=12)
        lock = dict(refs={key:"abc"},sources={("test-run",):meta},
                    metrics={tuple(map(str,key)):dict(ce="0.125",visible_singles="12")})
        tr.replayed(lock,meta,key,metric)
        for changed in ("refs","sources","metrics"):
            bad = deepcopy(lock)
            if changed=="refs":
                bad[changed][key] = "xyz"
            elif changed=="sources":
                bad[changed]["test-run",]["parent"] = "wrong"
            else:
                bad[changed][tuple(map(str,key))]["ce"] = "0.126"
            with self.subTest(changed=changed),self.assertRaisesRegex(ValueError,"drift"):
                tr.replayed(bad,meta,key,metric)

    def test_a8_receipt(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            d = root/"scores/a8"
            d.mkdir(parents=True)
            for name in ("metrics","sources","comparisons"):
                (d/(name+".csv")).write_text("placeholder")
            outputs = {p.name:tr.digest(p) for p in d.iterdir()}
            s = dict(outputs=outputs,stage="recheck",version=tr.rp.VERSION,
                     modules=tr.tp.modules(tr.tp.A8_MODULES),seed=tr.fc.SEED,draws=tr.fc.DRAWS,
                     a6="a"*64,choice="b"*64)
            new(d/"summary.json",s)
            with patch.object(tr.tp,"ROOT",root):
                self.assertEqual(tr.tp.a8_acceptance(d),s)
                (d/"sources.csv").write_text("changed")
                with self.assertRaisesRegex(ValueError,"outputs"):
                    tr.tp.a8_acceptance(d)

    def test_cost(self):
        costs = tr.costs([dict(study=k,gpu_hours=.25,peak_bytes=150) for k in ("A8","A9","A14")],
                         dict(reports={"r":dict(costs=dict(gpu_hours=.5))},gpu_hours=.5))
        self.assertEqual(costs["added_gpu_hours"],.75)
        self.assertEqual(costs["reused_recheck_gpu_hours"],.5)


if __name__=="__main__":
    unittest.main()
