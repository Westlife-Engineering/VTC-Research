"""C13e. Move a selected box towards its strongest intersecting heat cell. No mask inputs."""
import json
import numpy as np
from common import OUT,save,read_jsonl,parent_file,expired
from scorecard import read,parents
from semanticpair.area import shapes
from semanticpair.box import G,SIZE,axis
from semanticpair.score_box import P

SIDES=(100,146,200)
STEPS={"away":-.5,"keep":0.,"half":.5,"peak":1.}


def move(box,x,s):
    r,c,u,v=box
    ok=(axis(r,u)[:,None]*axis(c,v)[None,:]).ravel()>0
    peak=int(np.argmax(np.where(ok,x,-np.inf)))
    goal=(np.array(divmod(peak,G))+.5)*SIZE/G
    origin=np.array([r+u,c+v])*.5
    hw=np.array(shapes(s))
    out={}
    border={}
    for name,step in STEPS.items():
        t=origin+step*(goal-origin)
        lo=np.floor(t[None]+.5-hw*.5).astype(int)
        a=np.clip(lo,0,SIZE-hw)
        border[name]=bool((a!=lo).any())
        out[name]=np.c_[a,a+hw].tolist()
    return peak,out,border


def main():
    source=parents()[0]
    # C13d-area -> C13c-cross -> C12a.
    h01=read(read(read(source)["source"])["source"])["sources"]
    prior={(r["id"],r["s"]):r for r in read_jsonl(parent_file(source,"predictions.jsonl")) if r["s"] in SIDES}
    n=0
    with (OUT/"predictions.jsonl").open("x") as f:
        for p,run in zip(P,h01,strict=True):
            expired()
            cfg=read(run,"protocol.json")
            heat=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
            for i,uid in enumerate(cfg["ids"]):
                if (uid,SIDES[0]) not in prior:
                    continue
                x=heat[i,cfg["channels"].index("20.raw.eight")]
                for s in SIDES:
                    v=prior.pop((uid,s))
                    k=v["k"]
                    box=v["coords"]["AD"]
                    peak,rect,edge=move(box,x,s)
                    assert rect["keep"][k]==box and v["product"]==p
                    assert rect["keep"][0]==v["coords"]["AS"]
                    tied=v["counts"][k]
                    gap=abs(v["orient_margin"])
                    band=int(np.searchsorted([.01,.10,.25,.5],gap,side="left"))
                    bucket=int(np.searchsorted([1,4,32],tied,side="left"))
                    print(json.dumps(dict(id=uid,product=p,s=s,k=k,peak=peak,origin=box,rect=rect,edge=edge,
                        tie=tied,gap=gap,band=band,bucket=bucket),allow_nan=False),file=f)
                    n+=1
    assert n==len(SIDES)*506 and not prior
    save("summary.json",dict(n=n,source=source,sizes=SIDES,steps=STEPS,primary=146,
         note="Peak position found by untransformed heat over cells intersecting AD, raster ties."))
if __name__=="__main__":
    main()
