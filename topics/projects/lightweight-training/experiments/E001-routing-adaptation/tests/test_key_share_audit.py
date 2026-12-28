"""K3 answer and layout controls. No K3 run or model execution is needed."""
from collections import defaultdict
from copy import deepcopy
import gzip
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from lt import key_share_audit as ks
from lt.control_score import load_panels


class KeyShareAudit(unittest.TestCase):
    def test_effect_orientation(self):
        x=np.array([1,10,4,3,5,0,8],float)
        diff={k:b-a for k,(a,b) in ks.contrasts(x).items()}
        self.assertEqual((diff["total"],diff["content"],diff["share"],diff["interaction"]),(9,5,4,4))
        self.assertEqual((diff["drift"],diff["OD_vs_CD"],diff["content_minus_share"]),(1,1,1))
        rng=np.random.default_rng(11)
        v=ks.contrasts(rng.normal(size=(50,3,len(ks.ARMS))))
        g={k:b-a for k,(a,b) in v.items()}
        np.testing.assert_allclose(g["total"],g["content"]+g["share"],atol=1e-14)
        np.testing.assert_allclose(g["content_at_C"]-g["content_at_D"],g["interaction"],atol=1e-14)
        np.testing.assert_allclose(g["share_at_C"]-g["share_at_D"],g["interaction"],atol=1e-14)

    def test_paired_routes(self):
        boot=np.random.default_rng(23).normal(size=(41,1,2,len(ks.ARMS)))
        boot[:,:,1]=boot[:,:,0]
        boot[:,:,0,1]+=2
        res=list(ks.estimates(boot.mean(0),boot,["A"],{},boot))
        pick=next(v for v in res if v["route"]=="wide_minus_div" and v["effect"]=="total")
        np.testing.assert_allclose([pick[k] for k in ("delta","lo","hi")],2)
        self.assertIsNone(pick["up"])

    def test_layout_source_drift(self):
        groups=ks.k1.pool_groups(448,16)
        ref=dict(sources=groups,idx=[g[0] for g in groups],meta=dict(name="pool",grid=[4,4],hw=[16,16],k=16))
        locks=defaultdict(dict)
        row=dict(view_id="q",support_view_ids=["r"])
        idx=list(range(1,193,3))
        core=idx[:16]
        for ids in (core,idx):
            q=dict(idx=ids,sources=[[i] for i in ids],feature_sha256="a"*64,
                   meta=dict(k=len(ids),name="wide",hw=[16,16]))
            base=dict(view_id="q",id=0,route="wide",slots=[ref,q],positions=["p"])
            ks.k1.layout(row,base,"wide",len(ids),"native"+str(len(ids)),locks)
        for arm in ks.MODES:
            t=deepcopy(base)
            t["route"]="wide__"+arm
            active={"D":idx,"C":core,"O":idx[32:48]}[arm[0]]
            t["slots"][1]["meta"]["key_share"]=dict(core=core,arm=arm,source=arm[1],active=active,scope="tail")
            ks.layout(row,t,"wide",arm,locks)
        for key,bad in dict(core=idx[32:48],scope="all",source="C",active=core,arm="CD").items():
            u=deepcopy(t)
            u["slots"][1]["meta"]["key_share"][key]=bad
            with self.assertRaises(ValueError):
                ks.layout(row,u,"wide","OD",locks)
        u=deepcopy(t)
        u["slots"][1]["feature_sha256"]="b"*64
        for bad in (u,dict(t,positions=["moved"]),dict(t,view_id="new")):
            with self.assertRaises(ValueError):
                ks.layout(row,bad,"wide","OD",locks)

    def test_job_grid(self):
        configs={}
        for job in ks.read(ks.k2.CONFIG)["jobs"]:
            _,w,r,_=job["label"].split("-")
            configs["K3-"+w+"-"+r]=dict(action="eval",adapter="k3_"+w,key_share=r,share_version="share-v1",
                routes=[r+"__"+a for a in ks.MODES],init=job["init"],source_dir="synthetic",
                parents=job["parents"]+[Path(job["init"]).parent.name])
        def fake_read(p):
            if p.name=="sha256.json":
                return {"lt/"+m+".py":"one" for m in ("host","learn","worker","key_share")}
            return ks.k1.read(p)
        with patch.object(ks.k2,"passed",side_effect=lambda root,d:d),patch.object(
                ks.k1,"protocol",side_effect=lambda root,d,*args:configs[d]),patch.object(
                ks,"read",side_effect=fake_read),patch.object(ks,"digest",return_value="one"):
            self.assertEqual(len(ks.jobs(None,list(configs))[0]),4)
            with self.assertRaisesRegex(ValueError,"incomplete K3"):
                ks.jobs(None,[])
            with self.assertRaisesRegex(ValueError,"unknown"):
                ks.jobs(None,["K3-wide-div","K3-wide-div"])
            configs["K3-wide-div"]["parents"].pop(0)
            with self.assertRaisesRegex(ValueError,"job mismatch"):
                ks.jobs(None,list(configs))

    @unittest.skipUnless(os.getenv("K3_PARENT_AUDIT")=="1","optional registered K1 CPU fixture")
    def test_registered_k1_as_content_only(self):
        # Restrict this fixture to registered K1 files. The actual audit also revalidates
        # K1's native anchors via k2.parents. No K3 predictions are loaded here.
        root=Path(os.environ["LT_ROOT"])
        self.assertEqual(ks.digest(ks.k2.CONFIG),ks.k2.CONFIG_SHA)
        files=[]
        panels=load_panels(root/"manifests",ks.k1.DEVS,1,files)
        locks,arms=defaultdict(dict),{}
        dirs=[root/"runs"/p for p in dict.fromkeys(
            p for job in ks.read(ks.k2.CONFIG)["jobs"] for p in job["parents"])]
        for d in dirs:
            self.assertTrue(ks.k2.passed(root,d).startswith("K1-"))
        for d,w,n,r in ks.k1.jobs(root,dirs)[4:]:
            c=ks.k1.protocol(root,d,w,n,r)
            ks.run_predictions(d,panels,1,{c["adapter"]+"/"+s for s in c["routes"]},
                               defaultdict(dict),defaultdict(lambda:defaultdict(dict)),files)
            with (d/"pred.jsonl").open("rb") as f:
                for line in f:
                    p=ks.k1.rs.parse(line)
                    name=p["route"].split("__")[1]
                    arms.setdefault((w,r,name),{})[p["question_id"]]=p
            if "tail" not in [s.split("__")[1] for s in c["routes"]]:
                continue
            with gzip.open(d/"layouts.jsonl.gz") as f:
                for row in sum(panels.values(),[]):
                    base,*_=[ks.k1.rs.parse(next(f)) for _ in c["routes"]]
                    q=base["slots"][-1]
                    core=q["meta"].pop("key_access")["core"]
                    locks["idx"][row["view_id"],r,16]=core
                    ks.k1.layout(row,base,r,64,"native64",locks)
                    for a in ks.MODES:
                        active=ks.k1.policy(q["idx"],core,{"D":"dense","C":"tail","O":"offset"}[a[0]])["active"]
                        q["meta"]["key_share"]=dict(core=core,arm=a,source=a[1],active=active,scope="tail")
                        ks.layout(row,dict(base,route=r+"__"+a),r,a,locks)
        for w in ks.k1.WEIGHTS:
            for route in ks.k1.ROUTES:
                for a in ks.MODES:
                    arms[w,route,a]=arms[w,route,{"D":"dense","C":"tail","O":"offset"}[a[0]]]
        tables=ks.summarize(panels,arms,locks,2000,20261228)
        self.assertEqual(sum(r["first_changed"] for r in tables["endpoints"]),0)
        scores=tables["effects"]
        self.assertTrue(all(r["delta"]==r["lo"]==r["hi"]==0 for r in scores
                            if r["effect"] in ("share","interaction","drift")))
        select=[r for r in scores if r["panel"]=="pooled" and r["subset"]=="visible_vs_both"
                and r["metric"]=="AUROC" and r["effect"]=="content" and r["route"] in ks.k1.ROUTES]
        print("synthetic content AUROC",[(r["train"],r["route"],r["delta"],r["lo"],r["hi"]) for r in select])
        self.assertEqual([round(r["delta"],4) for r in select],[.0272,-.0852,.0413,-.0820])
        self.assertEqual([(round(r["lo"],4),round(r["hi"],4)) for r in select],
                         [(.005,.0525),(-.1276,-.0479),(.0187,.0663),(-.1306,-.0381)])
        counts=[r["pairs"] for r in scores if r["effect"]=="total" and r["metric"]=="pair_auc"
                and r["train"]=="wide" and r["route"]=="wide" and r["subset"]=="matched_both"]
        self.assertEqual(counts,[30,37,146])
        fixture=os.getenv("K3_SYNTHETIC_OUT")
        if fixture:
            out=Path(fixture)
            out.mkdir()
            ks.k1.save(out,tables,dict(synthetic=True,source="K1 content only",files=files))
        print("matched support",[(r["panel"],r["subset"],r["n"],r["pairs"],r["products"],r["max_reuse"])
               for r in scores if r["effect"]=="total" and r["metric"]=="pair_auc"
               and r["train"]=="wide" and r["route"]=="wide"])


if __name__=="__main__":
    unittest.main()
