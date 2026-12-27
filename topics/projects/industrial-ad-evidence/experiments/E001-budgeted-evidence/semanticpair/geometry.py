"""C13a. Same 506 images. No masks in proposals. Shape and centre controlled separately."""
import json
import numpy as np
from common import OUT,save,expired,PRODUCTS,EXPAND,parent_file,read_jsonl
from scorecard import parents,read
from semanticpair.choice import candidates,gaps,pick
from semanticpair.box import center,boxes,weights,evaluate,free,seed,TRANSPOSE,SHAPES,SIZE

ROUTES=("first","b16","b20","lang")
CENTERS=("box","peak")
POLICIES=("square","wide","tall","dynamic","transpose","permuted","random")
MAIN="b20.peak"


def assign(uid,x,y,tr):
    ws=candidates(x)
    assert tr["win"]==ws.tolist()
    assert gaps(y,ws)==tr["direct"]["20"]
    choice=dict(first=0,b16=pick(gaps(x,ws)["top2"]),b20=pick(gaps(y,ws)["top2"]),
                lang=pick(tr["obs"]["defective.single"]))
    result={}
    for block,d in ((16,x),(20,y)):
        z=weights(d)
        pool,i=free(z)
        result[f"free{block}"]=dict(rect=pool,best=i,border=None)
        for route in (("first","b16") if block==16 else ("b20","lang")):
            for method in CENTERS:
                win=ws[choice[route]]
                c=center(win,d,method=="peak")
                rect,edge=boxes(c)
                result[route+"."+method]=dict(rect=rect,best=int(evaluate(z,rect).argmax()),border=edge)
    return dict(uid=uid,choice=choice,options=result)


def controls(panel):
    n=len(panel)
    # One fixed cyclic permutation on an independently hashed order. No label stratification.
    ids=sorted(range(n),key=lambda j:seed(panel[j]["uid"],"exchange"))
    for i,j in zip(ids,ids[1:]+ids[:1]):
        a=panel[i]
        b=panel[j]
        assert i!=j
        a["donor"]=b["uid"]
        coords={}
        u=a["uid"]
        k=seed(u,"shape")%3
        for prefix,options in a["options"].items():
            best=options["best"]
            other=b["options"][prefix]["best"]
            picks=(0,1,2,best,TRANSPOSE[best],other,k)
            for name,t in zip(POLICIES,picks,strict=True):
                coords[prefix+"."+name]=options["rect"][t].tolist()
            options["rect"]=options["rect"].tolist()
        for label,t in (("square",0),("shape",k)):
            h,w=SHAPES[t]
            rng=np.random.default_rng(seed(u,"uniform."+label))
            row,col=rng.integers([0,0],[SIZE-h+1,SIZE-w+1]).tolist()
            coords["uniform."+label]=[row,col,row+h,col+w]
        a["coords"]=coords


def main():
    source=parents()[0]
    runs=read(source)["sources"]
    items={r["id"]:r for r in read_jsonl(parent_file(source,"predictions.jsonl"))}
    assert len(items)==506
    n=0
    with (OUT/"predictions.jsonl").open("x") as f:
        for p,run in zip(PRODUCTS+EXPAND,runs,strict=True):
            expired()
            cfg=read(run,"protocol.json")
            assert cfg["product"]==p and cfg["side"]==392
            heat=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
            k,l=[cfg["channels"].index(f"{b}.raw.eight") for b in (16,20)]
            panel=[]
            for i,uid in enumerate(cfg["ids"]):
                if uid in items:
                    obs=items.pop(uid)
                    assert obs["product"]==p
                    panel.append(dict(product=p,**assign(uid,heat[i,k],heat[i,l],obs)))
            controls(panel)
            for row in panel:
                rect=np.array(list(row["coords"].values()))
                assert rect.shape==(72,4) and rect.min()>=0 and rect.max()<=SIZE
                assert np.all((rect[:,2]-rect[:,0])*(rect[:,3]-rect[:,1])==21316)
                print(json.dumps(row,allow_nan=False),file=f)
                n+=1
    assert n==506 and not items
    save("summary.json",dict(source=source,n=n,arms=72,area=21316,primary=MAIN+".dynamic",
         square=MAIN+".square",shapes=SHAPES,score="squared positive excess above per-image median; integrate exactly"))
if __name__=="__main__":
    main()
