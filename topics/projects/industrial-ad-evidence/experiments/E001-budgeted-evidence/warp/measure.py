"""Z02. Complete uniform regression before any warped prediction for each tower."""
import json
import sys
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from accelerated.front import Layout
from accelerated.static import Capture
from common import OUT,expired,paired,parent_file,read_jsonl,save,sha,product_rows,PRODUCTS
from contrast.standalone import VisualOnly
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from warp.geometry import P,ARMS,SIDE,Resample,refs

D=(16,20,23)


def samples(p):
    tr=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    dev=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]
    r=refs(p)
    assert len(tr)==16 and len(r)==8 and all(v["official_pool"]=="train" and not v["label"] for v in tr+r)
    for field in ("id","group","file_sha256","rgb_sha256"):
        assert len(set(v[field] for v in r+tr+dev))==len(r+tr+dev)
    return r,tr+dev


def original(run,p,model,order,r,source):
    cfg=read(run,"design.json")
    assert cfg["size"]==model and cfg["product"]==p and cfg["side"]==SIDE
    assert [v["id"] for v in r]==cfg["references"]
    assert read(cfg["check"])["source"]==source
    pred=read_jsonl(parent_file(run,"predictions.jsonl"))[:len(order)]
    paired(pred,order)
    with np.load(parent_file(run,"arrays.npz"),allow_pickle=False) as data:
        x=data["maps"][:len(order)]
    assert all(s["sample_hash"]==sha(y.tobytes()) for s,y in zip(pred,x,strict=True))
    return x[:,[cfg["keys"].index("b"+str(i)) for i in D]]


class Encoder:
    def __init__(self,engine):
        self.layout=Layout(engine,SIDE)
        self.layout.rgb.zero_()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        self.cap=Capture(self.compute,stream)

    def compute(self):
        st=self.layout.state()
        return torch.stack([self.layout.advance(st,k).raster() for k in D])

    def __call__(self,im):
        self.layout.send(im)
        return self.cap()


def build(enc,images):
    x=normalize(torch.stack([enc(im).clone() for im in images]).float(),dim=-1)
    return [BlockBank(z,7) for z in x.unbind(1)]


def run(enc,banks,im):
    v=enc(im)
    return torch.stack([f(k) for f,k in zip(banks,v,strict=True)]).cpu().numpy()


@torch.inference_mode()
def main():
    model=sys.argv[1]
    geometry,base,source=parents()
    idx=read(base)["index"]
    cfg=read(geometry)
    grids=read(geometry,"grid.json")
    assert cfg["products"]==list(P) and cfg["arms"]==list(ARMS) and cfg["side"]==SIDE
    engine=VisualOnly(source,model)
    enc=Encoder(engine)
    saved={}
    total=0
    with (OUT/"predictions.jsonl").open("x") as file:
        for key in ARMS:
            for p in P:
                expired()
                r,rows=samples(p)
                assert cfg["refs"][p]==[v["id"] for v in r]
                f=Resample(np.array(grids[p][key]))
                refim=[f(load_rgb(v)) for v in r]
                assert [sha(x.tobytes()) for x in refim]==cfg["checks"][p][key]
                banks=build(enc,refim)
                if key=="uniform":
                    prior=original(idx[p]["392"][model],p,model,rows,r,source)
                    saved[p]=dict(ids=[v["id"] for v in rows],base=idx[p]["392"][model],maps={})
                assert saved[p]["ids"]==[v["id"] for v in rows]
                values=[]
                for i,row in enumerate(rows):
                    expired()
                    im=load_rgb(row)
                    out=f(im)
                    if key=="uniform":
                        assert out.tobytes()==im.resize((SIDE,SIDE),Image.Resampling.BICUBIC).tobytes()
                    y=run(enc,banks,out)
                    assert y.shape==(len(D),196) and np.isfinite(y).all()
                    if key=="uniform":
                        assert np.array_equal(y,prior[i]),(p,i,abs(y-prior[i]).max())
                    record=dict(product=p,id=row["id"],arm=key,role=row["role"],
                                pixels=sha(out.tobytes()),maps=sha(y.tobytes()))
                    file.write(json.dumps(record)+"\n")
                    values.append(y)
                file.flush()
                name=f"{p}-{key}.npy"
                np.save(OUT/name,np.stack(values),allow_pickle=False)
                saved[p]["maps"][key]=name
                total+=len(rows)
                del banks
                print(model,key,p,total,flush=True)
    assert total==602*len(ARMS)
    save("summary.json",dict(geometry=geometry,model=model,source=source,side=SIDE,layers=D,
                             products=P,index=saved,n=total,uniform_unchanged=602,
                             max_allocated_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
