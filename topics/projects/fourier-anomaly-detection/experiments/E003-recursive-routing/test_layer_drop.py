"""G30 CPU fixtures. No run registry, real samples or GPU needed."""
from collections import Counter
from copy import deepcopy
import unittest

import numpy as np

import layer_drop as ld
import stage_layer_drop as stage
from test_joint_diagnostics import sample, prediction, toy


def fixture(rec, full, fits):
    """Build R01/R12 fixed evidence, then the original G02, G06, G15, G17 and G18 witnesses."""
    g, bi = ld.g, ld.bi
    prior, model, _ = fits
    base, _, traj = toy(rec)
    original = {"A192":base}
    for j, name in enumerate((*g.ACTIONS,"ag","fg","ff","uniform")):
        row = prediction(rec,name,[*range(191),200+j])
        row["r"] = .5
        original[name] = row
    disagreement = g.disagreement(original)
    gates = {}
    for b, keep in ld.sg.bg.KEEP.items():
        data = full[list(keep)]
        branch, action, signals = ld.sg.bg.classify("b6_"+b+"_bin",data,model[b][0])
        q = bi.copy_action(original[action],"b6_"+b+"_bin",branch=="H",action,signals)
        q["maps_sha"] = g.sha_array(data)
        gates[b] = q
        if b in g.PARENTS:
            old = g.old.policy(data,prior[ld.sg.bg.KEY[b]],192)
            branch, action, x = g.resolve(old,disagreement)
            parent = g.PARENTS[b]
            original[parent] = dict(original[action],arm=parent,branch=branch,signals=old[2],x=x,
                                    steps=370 if branch=="U" else 192,maps_sha=q["maps_sha"])
    for row in traj.values():
        row["maps_sha"] = gates["m"]["maps_sha"]
    binary = {r["arm"]:r for r in gates.values()}
    low = {r["arm"]:r for r in ld.dm.g11.derive(rec,original,gates)}
    g02 = {}
    for drop in ld.DROPS:
        arm = "r_"+drop
        _,(b,act,x) = g.counterfactual(arm,{},disagreement,full,prior)
        source = original[act]
        g02[arm] = dict(id=rec["id"],role=rec["role"],arm=arm,branch=b,action=act,x=x,k=192,
                        **{k:source[k] for k in ("visual_hash","readout_arm","order",*g.READOUT)})
    g15 = {r["arm"]:r for r in ld.dm.derive(rec,original,binary,traj,low)}
    g17 = {r["arm"]:r for r in ld.sg.derive(full,model,original,gates,Counter())}
    g18 = {r["arm"]:r for r in ld.cuts.combine(original,traj,g17)}
    return original,binary,traj,low,g02,g15,g17,g18


class LayerDrop(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.normal = self.rng.random((12,4,576),dtype=np.float32)

    def test_deleted_layer_cannot_affect_fits_or_query(self):
        original = self.normal.copy()
        fits,_,audit = ld.learn(self.normal)
        np.testing.assert_array_equal(original,self.normal)
        for drop in ld.DROPS:
            keep = ld.KEEP[drop]
            missing, = set(range(4))-set(keep)
            alt = self.normal.copy()
            alt[:,missing] = 2
            again,_,other = ld.learn(alt)
            self.assertEqual(audit[drop],other[drop])
            for q in self.normal[:2]:
                got = ld.decide(q[list(keep)],fits[2][drop])
                q2 = q.copy()
                q2[missing] = 2
                self.assertEqual(got,ld.decide(q2[list(keep)],again[2][drop]))
                expected = ld.g.classify(q,fits[0][drop],keep,False)
                self.assertEqual(got["pkb"],(expected[0] != "L",{"PKB0131":expected[2]["PKB0131"]}))

    def test_full_replay_and_owner(self):
        fits,_,_ = ld.learn(self.normal)
        for i,value in ((0,0.),(3,2.)):
            rec = sample(i)
            full = np.full((4,576),value,np.float32)
            blocks = fixture(rec,full,fits)
            counts = Counter()
            results = list(ld.derive(rec,full,fits,blocks,counts))
            self.assertEqual([r["arm"] for r in results],ld.ARMS)
            self.assertEqual(sum(counts.values()),12)
            for row in results:
                drop, mode, suffix = ld.SPECS[row["arm"]]
                high = bool(value)
                action = ld.HIGH[suffix] if high else ld.bi.LOW
                source = blocks[2 if action == ld.dm.jd.JOINT else 0][action]
                self.assertEqual(row["branch"],"H" if high else "L")
                self.assertEqual(row["parent_arm"],ld.MOTHERS[mode,suffix])
                self.assertEqual(row["maps_sha"],ld.g.sha_array(full[list(ld.KEEP[drop])]))
                self.assertEqual(row["action"],action)
                self.assertTrue(all(row[k] == source[k] for k in ld.bi.SOURCE))

    def test_witness_drift(self):
        rec = sample()
        fits,_,_ = ld.learn(self.normal)
        full = self.normal[0]
        blocks = fixture(rec,full,fits)
        for i, arm, field in ((1,ld.ALIAS,"maps_sha"),(4,"r_no16","action"),
                              (5,"m15_p_lf_j","order"),(6,"e17_p_no_mean","signals"),
                              (7,"c18_p_j","readout_arm")):
            bad = deepcopy(blocks)
            bad[i][arm][field] = "bad"
            with self.subTest(arm=arm), self.assertRaises((AssertionError,ValueError)):
                list(ld.derive(rec,full,fits,bad,Counter()))

    def test_threshold_tie_and_invalid_values(self):
        layer = dict(layers=(np.zeros((1,3,1)),np.ones((1,3,1))))
        stats = {k:dict(mad=(np.array([0.]),np.array([1.]))) for k in ld.MODES.values()}
        q = np.full((3,576),ld.g.old.RISK_THRESHOLD*ld.g.old.MAD_TO_SD)
        # Two equal peaks leave exactly the same linear mix as their value.
        expected = ld.sg.raw(q[None].mean(1))["no_mean"][0]/ld.g.old.MAD_TO_SD
        flag, signals = ld.decide(q,(layer,stats))["nom"]
        self.assertEqual(signals["gate_value"],expected)
        self.assertEqual(flag,expected >= ld.g.old.RISK_THRESHOLD)
        self.normal[0,2,0] = np.nan
        with self.assertRaises(ValueError):
            ld.learn(self.normal)

    def test_cache_binding(self):
        from types import SimpleNamespace
        rec = sample()
        raw = self.rng.random((2,ld.maps.WIDTH),dtype=np.float32)
        expected = ld.maps.expand(raw)
        baseline = prediction(rec,ld.g.P61,list(range(192)))
        baseline["maps_sha"] = ld.g.sha_array(expected)
        signature = {k:baseline[k] for k in ld.g.SIGNATURE}
        entry = dict(id=rec["id"],image=rec["sha256"],signature=signature,file="cache")
        meta = dict(id=rec["id"],n=2,support_index=None,cached="cache",maps=baseline["maps_sha"],
                    visual=baseline["visual_hash"],signature=ld.digest(signature))
        evidence = SimpleNamespace(index={rec["id"]:meta},read=lambda item,full:dict(maxima=raw))
        np.testing.assert_array_equal(ld.query_maps(evidence,rec,entry,baseline,2),expected)
        for field in ("cached","maps","visual","signature"):
            damaged = SimpleNamespace(index={rec["id"]:dict(meta,**{field:"bad"})},read=evidence.read)
            with self.subTest(field=field), self.assertRaises(ValueError):
                ld.query_maps(damaged,rec,entry,baseline,2)

    def test_design_and_alias(self):
        self.assertEqual((len(ld.SPECS),len(set(ld.ARMS))),(12,11))
        self.assertNotIn(ld.ALIAS,ld.ARMS)
        self.assertEqual(ld.arm("no24","pkb","ub"),ld.ALIAS)
        pairs, facts = stage.design()
        names = {a for pair in pairs for a in pair}
        for a,(d,m,h) in ld.SPECS.items():
            self.assertIn((a,ld.MOTHERS[m,h]),pairs)
            self.assertIn((a,"r_"+d),pairs)
            self.assertEqual(facts[f"{d}_{m}_{h}_vs_p61"],[stage.P,"r_"+d,ld.MOTHERS[m,h],a])
        self.assertTrue(all(set(v) <= names for v in facts.values()))


if __name__ == "__main__":
    unittest.main()
