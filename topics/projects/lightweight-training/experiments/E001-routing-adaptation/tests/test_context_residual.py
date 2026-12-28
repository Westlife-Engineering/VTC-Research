"""CPU-only checks for the Z11 cross-product image reconstruction protocol."""
import os
from pathlib import Path
import csv
import unittest

import numpy as np
import torch

from lt import context_residual as z


def example(n=9,d=13):
    g=torch.Generator().manual_seed(42)
    tile=torch.randn(n,256,d,generator=g).bfloat16()
    x=z.normalized(tile)
    delta=z.normalized(x+.16*torch.randn(n,256,d,generator=g))-x
    return tile,x,delta


class Checks(unittest.TestCase):
    def test_folds(self):
        for kind,count,n in (("product",24,115),("camera",5,96),("joint",20,72)):
            folds=list(z.folds(kind))
            self.assertEqual(len(folds),count)
            self.assertEqual(sorted(i for _,test in folds for i in test),list(range(120)))
            for train,test in folds:
                self.assertEqual(len(train),n)
                self.assertFalse(set(train)&set(test))
                if kind!="product":
                    self.assertFalse({i%5 for i in train}&{i%5 for i in test})
                if kind!="camera":
                    self.assertFalse({i//5 for i in train}&{i//5 for i in test})
                self.assertTrue(all(i!=j for i,j in zip(test,test[-1:]+test[:-1])))

    def test_grid(self):
        _,x,_=example()
        g,b,l=z.parts(x)
        self.assertTrue(torch.allclose(z.merge((g,b,l)),x,atol=2e-7))
        for i in range(4):
            ids=z.block_index("cpu")==i
            self.assertEqual(ids.sum().item(),64)
            self.assertTrue(torch.allclose(g[:,0]+b[:,i],x[:,ids].mean(1),atol=2e-7))
            self.assertLess(l[:,ids].mean(1).abs().max().item(),2e-7)
        self.assertLess(b.mean(1).abs().max().item(),2e-7)
        self.assertTrue(torch.allclose(z.sq(x),z.sq(g)+z.sq(b)+z.sq(l),atol=1e-6))

    def test_no_target_leakage(self):
        tile,x,d=example()
        p=z.projection(x.shape[-1],8)
        state=z.fit(z.parts(x),z.parts(d),list(range(6)),p)
        x[6:]=float("nan")
        d[6:]=float("nan")
        other=z.fit(z.parts(x),z.parts(d),list(range(6)),p)
        self.assertTrue(torch.equal(state["base"],other["base"]))
        for a,b in zip(state["layers"],other["layers"]):
            for k in a:
                self.assertTrue(torch.equal(a[k],b[k]))
        for name in ("template","scalar","ridge"):
            self.assertTrue(torch.equal(z.correct(tile[-1],state,name),z.correct(tile[-1],other,name)))

    def test_scalar(self):
        _,x,_=example()
        alpha=[.19,-.41,-.23]
        parts=z.parts(x)
        d=z.merge([u*a for u,a in zip(parts,alpha)])+.01
        state=z.fit(parts,z.parts(d),list(range(6)),z.projection(x.shape[-1],8))
        self.assertTrue(torch.allclose(d[:6].mean(0),state["base"][0],atol=3e-7))
        np.testing.assert_allclose([e["alpha"].item() for e in state["layers"]],alpha,atol=1e-6)
        for v in z.components(x[6:],state):
            self.assertTrue(torch.allclose(z.merge(v)+state["base"],d[6:],atol=1e-6))

    def test_ridge(self):
        _,x,d=example()
        a=x.mean(1,keepdim=True)
        b=d.mean(1,keepdim=True)
        w=z.layer(a,b,list(range(7)))
        v=(a[:7]-w["x0"])[:,0].double()
        y=(b[:7]-b[:7].mean(0))[:,0].double()-v*w["alpha"]
        beta=torch.linalg.solve(v.T@v+torch.eye(v.shape[1])*w["penalty"],v.T@y)
        self.assertTrue(torch.allclose(beta,(w["left"]@w["right"]).double(),atol=1e-6))

    def test_counterfactuals(self):
        t,x,d=example()
        model=z.fit(z.parts(x),z.parts(d),list(range(6)),z.projection(x.shape[-1],8))
        values=dict(z.changes(x[6:],model))
        for mode in ("scalar","ridge"):
            self.assertTrue(torch.equal(values[mode+"_swap"][0],values[mode][-1]))
            self.assertTrue(torch.equal(values[mode+"_misplace"][:,0],values[mode][:,68]))
            self.assertFalse(torch.equal(values[mode+"_swap"],values[mode]))
            y=z.correct(t[-1],model,mode)
            ctrl=z.correct(t[-1],model,mode+"_angle")
            self.assertEqual(y.dtype,torch.bfloat16)
            self.assertLess((y.float().norm(dim=1)/t[-1].float().norm(dim=1)-1).abs().max().item(),.005)
            self.assertLess((z.dot(x[-1],z.normalized(y))-z.dot(x[-1],z.normalized(ctrl))).abs().max().item(),.003)
        with self.assertRaises(ValueError):
            z.correct(t[-1],model,"scalar_swap")

    def test_recomposition(self):
        t,x,d=example()
        s=z.fit(z.parts(x),z.parts(d),list(range(6)),z.projection(x.shape[-1],8))
        scores=dict(z.assess(t[6:],d[6:],s))
        for v in scores.values():
            self.assertTrue(torch.allclose(v["mean_sq"]+v["centered_sq"],2-2*v["cos"],atol=1e-6))
            if "raw_sq" in v:
                self.assertTrue(torch.allclose(v["raw_sq"],v["radial_sq"]+v["tangent_sq"],atol=1e-7))
        self.assertTrue(torch.allclose(scores["template"]["raw_sq"],scores["template"]["target_sq"],atol=1e-6))

    @unittest.skipUnless(os.environ.get("Z11_STRESS"),"additional six-product controls")
    @torch.inference_mode()
    def test_six_way(self):
        # Compare only held-out products and cameras, with exactly the same trained operator.
        folder=Path(os.environ["Z11_STRESS"])
        self.assertEqual(folder.parent,z.ROOT/"scores")
        meta=z.read(folder/"summary.json")
        self.assertEqual(meta["source"]["context_residual"],z.digest(Path(z.__file__)))
        self.assertEqual(z.digest(folder/"observations.csv"),meta["outputs"]["observations.csv"])
        with (folder/"observations.csv").open() as f:
            expected={(r["product"],r["camera"],r["mode"]):float(r["cos"])
                      for r in csv.DictReader(f) if r["kind"]=="joint"}
        tags,t,d,_=z.replay()
        xs=z.parts(z.normalized(t))
        ds=z.parts(d)
        P=z.projection(t.shape[-1])
        print("mode,product,camera,same,others,gap,hardest,grid_first,image_first")
        for train,test in z.folds("joint"):
            self.assertEqual(len({tags[i][0] for i in test}),6)
            self.assertEqual(len({tags[i][1] for i in test}),1)
            s=z.fit(xs,ds,train,P)
            x=z.normalized(t[test])
            ref=z.normalized(x+d[test])
            n=t[test].float().norm(dim=-1,keepdim=True)
            center=z.merge([w["x0"] for w in s["layers"]])+s["base"]
            global_only=center+x.mean(1,keepdim=True)-s["layers"][0]["x0"]
            outcomes=dict(center=(n*z.normalized(center)).bfloat16(),
                          global_only=(n*z.normalized(global_only)).bfloat16())
            for name,delta in z.changes(x,s):
                if name in ("template","scalar","ridge","only_block","only_cell"):
                    outcomes[name]=z.edit(x,n,s["base"]+delta)
            for mode,v in outcomes.items():
                score=torch.einsum("ild,jld->ijl",z.normalized(v),ref)
                for j,i in enumerate(test):
                    same=score[j,j]
                    other=score[j,torch.arange(6)!=j]
                    m=same.mean()
                    if mode not in ("center","global_only"):
                        self.assertAlmostEqual(m.item(),expected[(*tags[i],mode)],delta=1e-6)
                    values=[m,other.mean(),m-other.mean(),m-other.mean(1).max(),
                            (same>other.max(0).values).float().mean(),m>other.mean(1).max()]
                    print(",".join([mode,*tags[i],*[str(float(x)) for x in values]]))

    @unittest.skipUnless(os.environ.get("Z11_CONTRAST"),"post-hoc selectivity check")
    @torch.inference_mode()
    def test_contrast(self):
        folder=Path(os.environ["Z11_CONTRAST"])
        self.assertEqual(folder.parent,z.ROOT/"scores")
        meta=z.read(folder/"summary.json")
        self.assertEqual(meta["source"]["context_residual"],z.digest(Path(z.__file__)))
        self.assertEqual(z.digest(folder/"observations.csv"),meta["outputs"]["observations.csv"])
        with (folder/"observations.csv").open() as f:
            expected={(r["kind"],r["product"],r["camera"],r["mode"]):float(r["cos"])
                      for r in csv.DictReader(f)}
        tags,t,d,_=z.replay()
        xs=z.parts(z.normalized(t))
        ds=z.parts(d)
        P=z.projection(t.shape[-1])
        print("kind,mode,product,camera,cos,mean_sq,centered_sq,dose,gap,grid_first")
        for kind in ("product","joint"):
            for j,(train,test) in enumerate(z.folds(kind)):
                if kind=="product":
                    rec=meta["split"][j]
                    self.assertEqual(rec["test"],test)
                    path=folder/rec["file"]
                    self.assertEqual(z.digest(path),rec["sha256"])
                    s=torch.load(path,map_location="cpu",weights_only=True)
                else:
                    s=z.fit(xs,ds,train,P)
                x=z.normalized(t[test])
                ref=z.normalized(x+d[test])
                n=t[test].float().norm(dim=-1,keepdim=True)
                u=z.normalized(x+s["base"])
                a,b=[z.merge(v) for v in z.components(x,s)]
                outcomes=dict(template=u,non_scalar=z.normalized(x+s["base"]+(b-a)))
                for mode,v in (("scalar",a),("ridge",b)):
                    out=z.normalized(x+(s["base"]+v))
                    outcomes[mode]=out
                    outcomes[mode+"_mean"]=z.normalized(out-out.mean(1,keepdim=True)+u.mean(1,keepdim=True))
                for mode,v in outcomes.items():
                    y=z.normalized((n*v).bfloat16())
                    score=torch.einsum("ild,jld->ijl",y,ref)
                    err=y-ref
                    me=err.mean(1,keepdim=True)
                    for i,row in enumerate(test):
                        same=score[i,i]
                        others=score[i,torch.arange(len(test))!=i]
                        values=[same.mean(),z.sq(me)[i],z.sq(err-me)[i],z.angle(y[i:i+1],x[i:i+1])[0]]
                        if mode in ("template","scalar","ridge"):
                            self.assertAlmostEqual(values[0].item(),expected[(kind,*tags[row],mode)],delta=1e-6)
                        formatted=[str(float(q)) for q in values]
                        if kind=="joint":
                            formatted.extend([str(float(same.mean()-others.mean())),
                                              str(float((same>others.max(0).values).float().mean()))])
                        else:
                            formatted.extend(["",""])
                        print(",".join([kind,mode,*tags[row],*formatted]))

    @unittest.skipUnless(os.environ.get("Z11_REPLAY"),"verify residual-only deployment and controls")
    @torch.inference_mode()
    def test_replay(self):
        folder=Path(os.environ["Z11_REPLAY"])
        self.assertEqual(folder.parent,z.ROOT/"scores")
        meta=z.read(folder/"summary.json")
        self.assertEqual(meta["source"]["context_residual"],z.digest(Path(z.__file__)))
        tags,t,d,_=z.replay()
        print("product,camera,cos,angle,misplace,dose,dose_control,mean_sq,norm_error")
        for item in meta["split"][:24]:
            path=folder/item["file"]
            self.assertEqual(z.digest(path),item["sha256"])
            state=torch.load(path,map_location="cpu",weights_only=True)
            pure=dict(state,layers=[dict(w,alpha=torch.zeros_like(w["alpha"])) for w in state["layers"]])
            for i in item["test"]:
                x=z.normalized(t[i])
                y=z.normalized(x+d[i])
                scores=[]
                dose=[]
                for mode in ("ridge","ridge_angle","ridge_misplace"):
                    edited=z.correct(t[i],pure,mode)
                    u=z.normalized(edited)
                    scores.append(z.dot(u,y).mean().item())
                    dose.append(z.angle(x[None],u[None]).item())
                    if mode=="ridge":
                        norm=(edited.float().norm(dim=1)/t[i].float().norm(dim=1)-1).abs().max().item()
                        means=(u-y).mean(0).square().sum().item()
                self.assertLess(abs(dose[0]-dose[1]),.01)
                self.assertLess(norm,.003)
                print(",".join([*tags[i],*map(str,scores+dose[:2]+[means,norm])]))

    @unittest.skipUnless(os.environ.get("Z11_PACK"),"requires a Z11 CPU output directory")
    def test_archive(self):
        folder=Path(os.environ["Z11_PACK"])
        self.assertEqual(folder.parent,z.ROOT/"scores")
        meta=z.read(folder/"summary.json")
        self.assertEqual(meta["source"]["context_residual"],z.digest(Path(z.__file__)))
        self.assertEqual(meta["source_summary"],z.SOURCE)
        self.assertEqual(z.digest(folder/"plan.md"),z.PLAN)
        for name,h in meta["outputs"].items():
            self.assertEqual(z.digest(folder/name),h)
        tags,t,d,templates=z.replay()
        with (folder/"observations.csv").open() as f:
            expected={(r["product"],r["camera"],r["mode"]):float(r["cos"])
                      for r in csv.DictReader(f) if r["kind"]=="product"}
        errors=[]
        for j,item in enumerate(meta["split"][:24]):
            self.assertEqual(item["index"],j)
            self.assertEqual(item["test"],list(range(j*5,j*5+5)))
            f=folder/item["file"]
            self.assertEqual(z.digest(f),item["sha256"])
            model=torch.load(f,weights_only=True,map_location="cpu")
            self.assertLess((model["base"][0]-templates[item["product"]]).abs().max().item(),1e-6)
            for i in item["test"]:
                tile=t[i]
                whole=z.normalized(z.normalized(tile)+d[i])
                for mode in ("template","scalar","ridge","scalar_angle","ridge_angle"):
                    y=z.correct(tile,model,mode)
                    self.assertEqual(y.shape,(256,3584))
                    self.assertTrue(torch.isfinite(y).all())
                    actual=z.dot(z.normalized(y),whole).mean().item()
                    errors.append(abs(actual-expected[(*tags[i],mode)]))
        print("single-image replay",len(errors),"max cosine discrepancy",max(errors))
        self.assertLess(max(errors),1e-5)


if __name__=="__main__":
    unittest.main()

