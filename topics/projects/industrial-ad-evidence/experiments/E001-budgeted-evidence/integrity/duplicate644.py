"""Q08a. Verify which 644 replay was used, retaining both immutable receipts."""
from pathlib import Path
import json
import os
import numpy as np
from blind.guard import parent
from common import save,sha
from contrast.score import P
from scorecard import parents,read,table
from sealstage.rules import binary

FIRST="20261227T034640Z-gpu39-1d331041e0e24ebebb89072efdb83451"
USE="20261227T034815Z-gpu39-9a739ebe80d44967b51e505311a31934"


def main():
    old,new=parents()[:2]
    assert (old,new)==(FIRST,USE)
    ids={}
    for path in (Path(os.environ["IED_EXP"])/"results"/"runs").glob("*.json"):
        m=json.loads(path.read_bytes())
        ids[m["run_id"]]=m
    assert {i for i,v in ids.items() if v.get("tag")=="DINO53a-644" and v["status"]=="passed"}=={old,new}
    def consumers(uid):
        return sorted(k for k,v in ids.items() if uid in v.get("parent_run_ids",[]))
    assert consumers(old)==[new] and consumers(new)
    first,second=[parent(k,"DINO53a-644") for k in (old,new)]
    def code(c):
        f=(c[0]/"source/nativerange/dense.py").read_bytes()
        assert sha(f)==read(c[0].name,"source.json")["nativerange/dense.py"]
        return f
    a=code(first)
    b=code(second)
    assert a!=b and a.replace(b"h=F.normalize(third.float(),dim=2).half().cpu().numpy()",
        b"h=torch.stack([F.normalize(v.float(),dim=1).half() for v in third]).cpu().numpy()")==b
    report=[]
    for p in P:
        assert read(old,p+".json")==read(new,p+".json")
        with np.load(binary(first,p+".npz")) as x,np.load(binary(second,p+".npz")) as y:
            assert sorted(x.files)==sorted(y.files)
            for k in x.files:
                u,v=x[k],y[k]
                assert u.shape==v.shape and u.dtype==v.dtype and np.isfinite(u).all() and np.isfinite(v).all()
                report.append(dict(product=p,field=k,elements=u.size,changed=(u!=v).sum(),
                    max_abs=np.max(np.abs(u.astype(float)-v.astype(float)),initial=0)))
    table("fields.csv",report)
    save("summary.json",dict(before=old,use=new,consumers=consumers(new),old_children=consumers(old),
          prior_source=sha(a),revised_source=sha(b),arrays=len(report),values=sum(v["elements"] for v in report),
          changed=sum(int(v["changed"]) for v in report),changed_arrays=sum(int(v["changed"]>0) for v in report),
          advice="The earlier 644 is a provenance parent of the rerun only. Resolve downstream by complete id."))


if __name__=="__main__":
    main()
