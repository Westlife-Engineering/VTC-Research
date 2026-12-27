"""Audit failed first-fold receipts against the converged fit and independently verify gradients."""
import json
import numpy as np
from common import ROOT,parent_file,sha,save,expired
from contrast.score import P
from peakbudget.fit import features
from scorecard import parents,read


def main():
    fit,before,failed=parents()[:3]
    assert read(fit)["inputs"]==[before,failed]
    old=ROOT/"runs"/failed
    assert json.loads((old/"run.json").read_text())["status"]=="failed"
    audit=json.loads((old/"artifacts.json").read_text())
    def failed_file(name):
        raw=(old/name).read_bytes()
        assert len(raw)==audit[name]["size_bytes"] and sha(raw)==audit[name]["sha256"]
        return old/name
    assert "AssertionError" in failed_file("stdout.log").read_text()
    err=proberr=0.
    changes=0
    for p in P:
        for suffix in ("predict","mean.0","mean.1"):
            name=f"{p}-0.{suffix}.npz"
            with np.load(parent_file(fit,name)) as good,np.load(failed_file(name)) as bad:
                if suffix=="predict":
                    err=max(err,float(abs(good["weights"]-bad["weights"]).max()))
                    proberr=max(proberr,float(abs(good["prob"]-bad["prob"]).max()))
                else:
                    changes+=sum(int((good[k]!=bad[k]).sum()) for k in ("quota","online"))
    gmax=0.
    for fold in range(8):
        expired()
        items={}
        for q in P:
            with np.load(parent_file(before,f"{q}-{fold}.npz")) as f:
                items[q]=features(f["raw"][:16])[0],f["peaks"]
        for p in P:
            with np.load(parent_file(fit,f"{p}-{fold}.predict.npz")) as f:
                weights=f["weights"]
                np.testing.assert_allclose(f["prob"].sum(1),1,rtol=0,atol=1.e-12)
            for k,d in enumerate((6,6,1)):
                w=weights[k,:d]
                grad=[]
                for q in P:
                    if p==q:
                        continue
                    x,y=items[q]
                    for i in range(16):
                        z=x[i,:,:d]
                        v=z@w
                        mass=np.exp(v-v.max())
                        grad.append(np.average(z,axis=0,weights=mass)-z[y[(i-(k==1))%16]].mean(0))
                gmax=max(gmax,float(abs(np.mean(grad,0)+.1*w).max()))
    assert gmax<1.e-7
    save("summary.json",dict(inputs=parents(),firstgroup_weights=err,firstgroup_probs=proberr,
                             firstgroup_changed=changes,worst_gradient=gmax,heads=144))


if __name__=="__main__":
    main()
