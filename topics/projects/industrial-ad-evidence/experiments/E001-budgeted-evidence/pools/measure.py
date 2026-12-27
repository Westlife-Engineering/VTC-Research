"""W11. Read five layers of the original fit controls. Check all trainfit against M02."""
import numpy as np
import torch
from torch.nn.functional import normalize
from common import OUT,expired,parent_file,save,sha
from contrast.standalone import VisualOnly
from contrast.score import load,NAMES,P
from decision.sequence import BLOCKS
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read
from stability.repeat import original
from synth.blocked import BlockBank
from vision import prefix


@torch.inference_mode()
def main():
    u22,root,old,source=parents()
    assert read(u22)["source"]==root and read(old)["model"]=="7B"
    idx=read(root)["index"]
    engine=VisualOnly(source,"7B")
    details={}
    for p in P:
        rows,h,g,refs=groups(p)
        fit=original(p)
        for field in ("group","id","file_sha256","rgb_sha256"):
            assert len({r[field] for r in refs+rows+fit})==len(refs+rows+fit)
        run=idx[p]["392"]["7B"]
        assert read(read(run,"design.json")["check"])["source"]==source
        ctrl=load(run)
        assert ctrl[:4]==(p,392,"7B",rows)
        prev=read(old)["maps"][p+"-392"]
        ids=[r["id"] for r in fit]
        assert prev["ids"]==ids and prev["refs"]==[r["id"] for r in refs]
        assert prev["source"]==run
        old20=np.load(parent_file(old,f"{p}-392.npy"),allow_pickle=False)
        assert sha(old20.tobytes())==prev["sha"]

        def encode(r):
            expired()
            st=prefix.start(engine,load_rgb(r),392)
            return [prefix.advance(engine,st,j).raster() for j in BLOCKS]

        bank=torch.stack([torch.stack(encode(q)) for q in refs])
        banks=[BlockBank(normalize(x.float(),dim=-1),7) for x in bank.unbind(1)]
        def predict(r):
            return torch.stack([b(x) for b,x in zip(banks,encode(r),strict=True)]).cpu().numpy()
        target=ctrl[6][:16,[NAMES.index(f"b{j}") for j in BLOCKS]]
        assert np.array_equal(np.stack([predict(r) for r in rows[:16]]),target)
        maps=np.stack([predict(r) for r in fit])
        assert np.isfinite(maps).all() and maps.shape==(16,5,196)
        assert np.array_equal(maps[:,BLOCKS.index(20)],old20)
        np.save(OUT/f"{p}.npy",maps,allow_pickle=False)
        details[p]=dict(ids=ids,trainfit=[r["id"] for r in rows[:16]],ref=prev["refs"],prior=run,sha=sha(maps.tobytes()))
        print(p,"verified")
        del banks,bank
    save("summary.json",dict(u22=u22,m02=root,w04=old,source=source,model="7B",side=392,
                             blocks=BLOCKS,details=details,n=96,trainfit=96,checks=96*6))


if __name__=="__main__":
    main()
