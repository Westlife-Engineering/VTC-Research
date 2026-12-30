"""CPU-only T4 regression tests. Independent fold, tie, budget and group checks."""
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from e002 import inc_exit as ex, inc_exit_stats as st
from e002 import inc_fuse as f, inc_geom_fuse as geom


def dataset(parent, name, batches, per_batch, rng):
    root = parent/name
    path = root/"dataset/data"
    path.mkdir(parents=True)
    pairs, items, data = {}, [], {}
    for b in range(batches):
        for k in range(18):
            for j in range(per_batch):
                pid = f"{name}-{b}-{k:02d}-{j:02d}"
                p = dict(pair_id=pid,batch=str(b),product=str(k),camera="C1",bin="tiny",
                         code="QS" if j==0 else "HS",support={"R1":f"a{k}","R2":f"b{k}"})
                for role in ("visible","normal"):
                    v = pid+role
                    p[role] = dict(view_id=v,group_id=v,area_bin=p["bin"])
                    items.append(dict(pair_id=pid,view_id=v,role=role,product=str(k),group_id=v,
                                      camera="C1",defect_code=p["code"] if role=="visible" else "OK"))
                pairs[pid] = p
                for s in ("R1","R2"):
                    for feat in (*ex.FEATURES,"g24"):
                        data.setdefault((s,feat),{})[pid] = rng.normal(size=2)+[1.,0.]
    manifest = []
    for tag,rows in (("pairs.jsonl",pairs.values()),("items.jsonl",items)):
        dest = path/tag
        dest.write_text("".join(json.dumps(r)+"\n" for r in rows))
        manifest.append(f.sha(dest.read_bytes())+" "+tag)
    (path/"MANIFEST.sha256").write_text("\n".join(manifest)+"\n")
    return root,pairs,data


def save(folder, source, prior=None, hashes=None):
    root,pairs,data = source
    folder.mkdir(parents=True)
    audit = dict(schema=geom.SCHEMA,root=str(root),frozen=None,inputs=hashes or {},
                 manifest=f.sha((root/"dataset/data/MANIFEST.sha256").read_bytes()),
                 batches=Counter(p["batch"] for p in pairs.values()),sha={})
    def table(name,rows):
        with (folder/name).open("w",newline="") as stream:
            writer = csv.DictWriter(stream,list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        audit["sha"][name] = f.sha((folder/name).read_bytes())
    table("inputs.csv",[dict(support=s,key=k,pair_id=i,support_view=pairs[i]["support"][s],v=v,n=n)
                        for (s,k),col in data.items() if k in ex.FEATURES for i,(v,n) in col.items()])
    if prior is not None:
        audit["frozen"] = str(prior[0]/"summary/geom-frozen")
        rows,_ = geom.evaluate(pairs,data,ex.FEATURES[:2],prior[1:])
        table("cases.csv",[r for r in rows if (r["arm"],r["method"]) in ex.CONTROLS])
    (folder/"audit.json").write_text(json.dumps(audit))


class TestExit(unittest.TestCase):
    def test_refit_and_strict_tie(self):
        vals = np.arange(20.)
        x = np.column_stack([vals,vals**2,19-vals*.5,vals[::-1]])
        held = np.array([[[1000,8,14.25,0],[1000,9,14.24,1]]])
        flags,g,_,_,gates,params = ex.fit(x[None],held)
        self.assertEqual(params["g16_median"][0],14.25)
        self.assertEqual(g.tolist(),[[[True,False]]])
        self.assertEqual(gates["exit_m"].tolist(),[[7.,8.]])
        self.assertFalse(flags["exit_m"][0,0,1].any())
        held[0,0,0] = 7.
        self.assertFalse(ex.fit(x[None],held)[0]["exit_m"][0,0,0].any())
        x[:,2] = 0.
        with self.assertRaises(ValueError):
            ex.fit(x[None],held)

    def test_batched_refits_match_scalar(self):
        rng = np.random.default_rng(8)
        train,test = rng.normal(size=(5,170,4)),rng.normal(size=(7,2,4))
        flags,g,h,scores,cuts,_ = ex.fit(train,test)
        for j,z in enumerate(train):
            tr = np.ascontiguousarray(z[:,[0,2]])
            result,th,mean,sd = geom.fit(tr,test[...,[0,2]])
            np.testing.assert_array_equal(scores["all28"][j],result)
            np.testing.assert_array_equal(cuts["all28"][j],[th["t10"],th["t5"]])
            for arm,mask,k in (("exit28",g,2),("local28",h,3)):
                raw = ((tr-mean)/sd).sum(-1)
                raw[z[:,k]<np.median(z[:,k])] = -np.inf
                for i,t in enumerate(f.TARGETS):
                    gate = f.cutoff(raw,t)
                    np.testing.assert_array_equal(flags[arm][j,:,:,i],mask[j] & (result>gate))
            self.assertFalse((flags["fixed28"][j]&~flags["exit28"][j]).any())

    def test_random_mix_and_independent_supports(self):
        pairs = {i:dict(product="p",camera=i//2) for i in range(4)}
        calls = np.array([[[1,0],[0,0],[1,1],[1,0]]],bool)
        all_yes = np.ones((1,4,2,2),bool)
        prob,mix = st.camera_mix(pairs,calls,all_yes,~all_yes)
        np.testing.assert_equal(prob[0,:2],.25)
        np.testing.assert_equal(prob[0,2:],.75)
        self.assertEqual(mix[...,0].sum(),calls.sum())
        both = st.joint(mix,mix)
        np.testing.assert_equal(both[0,0,0],.25**2)
        np.testing.assert_equal(both[0,0,1],1-.75**2)

    def test_full_reference_and_tamper(self):
        with TemporaryDirectory(prefix="exit-test-") as where:
            parent = Path(where)
            rng = np.random.default_rng(44)
            old = dataset(parent,"X",1,20,rng)
            new = dataset(parent,"Y",2,2,rng)
            frozen = old[0]/"summary/geom-frozen"
            folder = new[0]/"summary/geom-fuse"
            save(frozen,old)
            hashes = {str(p):f.sha(p.read_bytes()) for p in frozen.iterdir()}
            save(folder,new,old,hashes)
            out = parent/"results"
            ex.run(new[0],frozen,out,draws=7)
            audit = json.loads((out/"audit.json").read_text())
            self.assertEqual(audit["f7_controls_checked"],16*len(new[1]))
            self.assertEqual(audit["records"]["folds.csv"],144)
            with (out/"cases.csv").open() as h:
                for row in csv.DictReader(h):
                    if row["arm"]=="fixed28":
                        for t in ("10","5"):
                            self.assertEqual(int(row["hit"+t]),int(row["base"+t])*int(row["call"]))
            with self.assertRaises(ValueError):
                ex.run(new[0],frozen,out,draws=3)
            with (folder/"cases.csv").open() as h:
                rows = list(csv.DictReader(h))
            rows[0]["hit10"] = str(1-int(rows[0]["hit10"]))
            with (folder/"cases.csv").open("w",newline="") as h:
                wr = csv.DictWriter(h,list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            meta = json.loads((folder/"audit.json").read_text())
            meta["sha"]["cases.csv"] = f.sha((folder/"cases.csv").read_bytes())
            (folder/"audit.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"F7 control disagreement"):
                ex.run(new[0],frozen,parent/"bad",draws=2)
            (frozen/"inputs.csv").write_text("tampered")
            with self.assertRaises(ValueError):
                ex.source(new[0],frozen,{})


if __name__=="__main__":
    unittest.main()
