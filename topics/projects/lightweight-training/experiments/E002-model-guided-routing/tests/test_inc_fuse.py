"""CPU checks on synthetic F3 scores. No checkpoint or torch import."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from e002 import inc_fuse as f

ARM = "late24.pool"


def sample(prefix, batch_count):
    pairs, m, d = {}, {}, {}
    for i in range(18):
        for b in range(batch_count):
            for j in range(2):
                key = f"{prefix}/{b}/{i}/{j}"
                pairs[key] = dict(product=str(i),camera="C1",batch=str(b),
                                  visible=dict(view_id=key+"a"),normal=dict(view_id=key+"b"),
                                  support={"R1":"r","R2":"s"},bin="tiny" if j else "larger",
                                  code="QS" if i==1 else "CH")
                m[key] = (100+i, b*100+i)
                d[key] = (200+i, b*10+2*j+i)
    return pairs, {("R1",ARM):m,("R1",f.FEATURE):d}


class FusionTests(unittest.TestCase):
    def test_transform_and_cutoffs(self):
        train = np.array([[0.,0.],[2.,4.]])
        x = np.array([[1.,4.],[4.,1.]])
        np.testing.assert_array_equal(f.transform(train,"z")(x),[1.,2.5])
        np.testing.assert_array_equal(f.transform(train,"rank")(x),[2,3])
        self.assertIsNone(f.transform(train*0,"z"))
        self.assertEqual(f.cutoff(np.arange(170),10),152)
        self.assertEqual(f.cutoff(np.arange(170),5),161)
        self.assertEqual(f.cutoff(np.array([1,2,3,3]),10),3)

    def test_shuffle_is_blind_and_excludes_singletons(self):
        pairs,_ = sample("x",4)
        del pairs["x/1/2/0"]
        swap = f.shuffled(pairs)
        self.assertNotIn("x/1/2/1",swap)
        self.assertEqual(set(swap),{s for s,_ in swap.values()})
        for pid,(s,_) in swap.items():
            self.assertNotEqual(pid,s)
            for k in ("batch","product","camera"):
                self.assertEqual(pairs[pid][k],pairs[s][k])
        pid = "x/0/1/0"
        pairs[pid]["visible"],pairs[pid]["normal"] = pairs[pid]["normal"],pairs[pid]["visible"]
        changed = f.shuffled(dict(reversed(list(pairs.items()))))
        for key,(s,rev) in swap.items():
            self.assertEqual(changed[key],(s,rev ^ (pid in (key,s))))

    def test_normal_only_other_products_parent_and_partial_rows(self):
        pairs,tab = sample("x",4)
        parent,base = sample("p",1)
        def compute(data):
            return f.evaluate(pairs,parent,data,base,[ARM],["R1"])
        rows,folds = compute(tab)
        self.assertEqual(len(rows),len(pairs)*11)
        self.assertTrue(all(r["status"]=="ok" for r in rows))
        self.assertTrue(all(r["n_fit"]==34 for r in folds))
        def ref(z):
            return [r for r in z if r["product"]=="1" and r["batch"]=="3"]
        for fold in ref(folds):
            if fold["method"] == "m":
                self.assertEqual(fold["t10"],16+(300 if fold["policy"]=="batch" else 0))
        changed = copy.deepcopy(tab)
        for values in changed.values():
            for key,(v,n) in values.items():
                values[key] = v+999, n+999 if pairs[key]["product"]=="1" else n
        # Only the diagnostic blind shuffle can have positive donors.
        def regular(z):
            return [r for r in ref(z) if r["method"]!="shuffle_refit"]
        self.assertEqual(regular(folds),regular(compute(changed)[1]))
        del changed["R1",ARM]["x/3/1/0"]
        rows,folds = compute(changed)
        self.assertTrue(any(r["status"]=="partial_fit" for r in folds))
        main,groups = f.summarize(rows)
        self.assertTrue(all(r["missing"] == int(r["method"]!="pure") for r in main))
        self.assertTrue(all("fp10" not in r for r in groups if r["axis"] in ("bin","code","defect")))
        rows,folds = compute({})
        self.assertTrue(all(("missing_calibration_products" in r["status"]) == (r["policy"] == "batch") for r in rows))
        self.assertTrue(all(r["n"]==0 for r in f.summarize(rows)[0]))

    def test_shuffle_threshold_uses_normals_after_permutation(self):
        pairs,tab = sample("x",1)
        parent,base = sample("p",1)
        rows,folds = f.evaluate(pairs,parent,tab,base,[ARM],["R1"])
        by = {(r["method"],r["pair_id"]):r for r in rows if r["policy"]=="batch"}
        scores = []
        fold, = [r for r in folds if r["product"]=="1" and r["method"]=="shuffle_refit"]
        for pid,p in pairs.items():
            s = by["shuffle",pid]
            self.assertEqual(s["n"],by["shuffle_refit",pid]["n"])
            self.assertEqual(s["t10"],by["z",pid]["t10"])
            if p["product"]!="1":
                m,d = tab["R1",ARM][pid][1],tab["R1",f.FEATURE][s["donor_pair"]][1-s["donor_swap"]]
                scores.append((m-fold["m_mean"])/fold["m_sd"]+(d-fold["d_mean"])/fold["d_sd"])
        self.assertAlmostEqual(fold["t10"],sorted(scores,reverse=True)[3])

    def test_duplicates_and_hashes(self):
        pairs,_ = sample("x",1)
        with tempfile.TemporaryDirectory() as tmp:
            def table(name,v):
                path = Path(tmp)/name/"cases.csv"
                path.parent.mkdir()
                data = f"arm,pair_id,product,camera,bin,v,n\n{ARM},x/0/1/0,1,C1,larger,{v},2\n".encode()
                path.write_bytes(data)
                path.with_name("audit.json").write_text(json.dumps(
                    {"manifest":"abc","sha":{"cases.csv":f.sha(data)}}))
                return path
            a,b = table("first",3),table("other",4)
            _,dup = f.tables([a,a],pairs,"abc",[ARM],{})
            self.assertEqual(dup,{ARM:1})
            with self.assertRaisesRegex(ValueError,"conflicting"):
                f.tables([a,b],pairs,"abc",[ARM],{})
            a.write_bytes(b.read_bytes())
            with self.assertRaisesRegex(ValueError,"unverified"):
                f.tables([a],pairs,"abc",[ARM],{})


if __name__ == "__main__":
    unittest.main()
