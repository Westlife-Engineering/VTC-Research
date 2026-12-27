"""Independent reconstruction, using no probe geometry helpers."""
import csv
from itertools import product
import numpy as np
from PIL import Image
from common import sha,save,parent_file,product_rows,read_jsonl
from scorecard import parents,read
from roles.data import load_rgb


def images(p,win,j):
    y,x=divmod(win[0],14)
    image=load_rgb(p).resize((392,392),Image.Resampling.BICUBIC)
    v=np.array(image)[y*28:y*28+56,x*28:x*28+56]
    m=np.asarray(Image.fromarray(v).resize((224,224),Image.Resampling.BICUBIC),int)
    base=103+np.rint(m*80/255).astype(int)
    a,b=(56,168) if j%2==0 else (168,56)
    xx,yy=np.meshgrid(np.arange(224)+.5,np.arange(224)+.5)
    dot=(xx-a)**2+(yy-a)**2<11**2
    line=(abs(xx-a)<24)&(abs(yy-a)<4)
    if j>1:
        line=line.T
    col=(abs(xx-b)<24)&(abs(yy-b)<24)
    def card(s,k):
        v=base.copy()
        v[dot if s<0 else line]-=96
        v[col,0]+=72*k
        v[col,-1]-=72*k
        assert np.all((v>=0)&(v<=255))
        return v.astype('uint8')
    return base.astype('uint8'),card


def main():
    primary,left,right,report=parents()[:4]
    assert read(report)["inputs"][:3]==[primary,left,right]
    raw=read_jsonl(parent_file(primary,"events.jsonl"))
    index={(r["id"],r["s"],r["k"]):r for r in raw}
    rows={r["id"]:r for p in set(a["product"] for a in raw)
          for r in product_rows(p,"trainfit",("trainfit",))["trainfit"][:4]}
    hits={}
    n=0
    for prior in (left,right):
        for r in read_jsonl(parent_file(prior,"events.jsonl")):
            s,k=r["s"],r["k"]
            item=index.pop((r["id"],s,k))
            base,pair=images(rows[r["id"]],r["window"],r["j"])
            assert sha(base.tobytes())==r["base"]
            assert sha(np.concatenate((pair(s,k),pair(-s,-k)),axis=1).tobytes())==r["rgb"]
            a,b=(set(w) for w in item["sites"])
            counts=dict(shape=(4,0),colour=(0,4),split=(2,2),complement=(2,2),wrong=(2,2),
                        normal=(2,2),uniform=(1,1),background=(0,0),rgb=(4,4),both=(4,4))
            for name,v in r["layouts"].items():
                x=set(v["row"])
                assert len(x)==16 and set(v["position"])==x
                assert (len(x&a),len(x&b))==counts[name]
                assert sum(v["normal"])==4*(name=="normal")
                assert sum(i!=j for i,j in zip(v["row"],v["position"]))==4*(name=="wrong")
            arms=r["arms"]
            arms["full"]=item["obs"]
            targets={"line":s,"dot":-s,"red":k,"blue":-k}
            for cond in ("p","m"):
                for name in [*arms,"task","anti"]:
                    def check(w):
                        key=name
                        if name in ("task","anti"):
                            key="shape" if (w in ("line","dot"))==(name=="task") else "colour"
                        i=int((targets[w]>0)!=(cond=="p"))
                        u=arms[key][w+"."+cond]["logits"]
                        return u[i]>u[1-i]
                    for s0,c0 in product(("line","dot"),("red","blue")):
                        key=name,int(targets[s0]!=targets[c0])
                        hits[key]=hits.get(key,0)+int(check(s0) and check(c0))
            n+=1
    assert n==96 and not index
    for c in (0,1):
        hits["half",c]=(hits["split",c]+hits["complement",c])/2
    for line in csv.DictReader(parent_file(report,"retention.csv").open()):
        assert hits[line["arm"],int(line["conflict"])]==float(line["correct"])
        assert float(line["both_full"])+float(line["saved"])==float(line["correct"])
    for r in csv.DictReader(parent_file(report,"compare.csv").open()):
        i=int(r["conflict"])
        assert hits[r["arm"],i]-hits[r["base"],i]==float(r["gain"])-float(r["loss"])
    save("summary.json",dict(inputs=parents(),rgb=n,counts=len(hits),examples=len(rows)))


if __name__=="__main__":
    main()
