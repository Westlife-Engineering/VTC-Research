"""T4m. Independent M05 decoding, full-resolution query bank, raw layer 14 measurements."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,product_rows,save
from contrast.runtime import start,advance
from contrast.standalone import VisualOnly
from accelerated.verify import PRODUCT_ORDER,dev
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from vision.analyze import reduce

KEY="7B.392.b14"


def product(e,p):
    def feature(row):
        state=start(e,load_rgb(row),KEY)
        return advance(e,state,KEY)
    ref=product_rows(p,"extra",roles=("extra",))["extra"]
    train=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    queries=train+dev(p)
    assert len({r["group"] for r in ref+queries})==len(queries)+8
    assert all(not q["label"] and q["official_pool"]=="train" for q in ref+train)
    bank=BlockBank(torch.stack([F.normalize(feature(r).float(),dim=-1) for r in ref]),7)
    cells=[]
    for q in queries:
        expired()
        cells.append(bank(feature(q)).cpu().numpy())
    maps=np.stack(cells)
    assert maps.shape==(len(queries),196) and np.isfinite(maps).all()
    raw=reduce(maps,2)
    z=(raw-raw[:16].mean())/raw[:16].std()
    np.save(OUT/(p+".npy"),maps,allow_pickle=False)
    save(p+".json",dict(ids=[r["id"] for r in queries],refs=[r["id"] for r in ref],
                        raw=raw.tolist(),z=z.tolist(),cut=float(z[:16].max())))
    return len(queries)


@torch.inference_mode()
def main():
    ctrl=parents()[0]
    e={"7B":VisualOnly(read(ctrl)["source"],"7B")}
    n=sum(product(e,p) for p in PRODUCT_ORDER)
    assert n==602
    save("summary.json",dict(ctrl=ctrl,n=n,trainfit=96,dev=506,key=KEY))


if __name__=="__main__":
    main()
