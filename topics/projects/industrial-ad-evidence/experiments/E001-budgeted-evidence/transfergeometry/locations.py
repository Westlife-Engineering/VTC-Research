"""DINO38a. Generate frozen VH, median and zero pairs with the same unmodified scores."""
import numpy as np
from common import OUT,expired,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from mapfusion.pair import resize
from mapfusion.subpixel import SUB,move
from peakspace.peaks import select
from scorecard import parents,read,table
from subpatch.features import quantize
from subpatch.service import local_features
from subpatch.online import neighborhoods
from vten.read_maps import view,SCALES
from smalltower.pairs import gate

HEADS=("zero","median","VH")
VIEWS=("first","high","shape50")

def locate(z,values,sites,n,heads):
    near=z.reshape(len(z),-1)[np.arange(len(z))[:,None,None],neighborhoods(n)[sites]]
    joined=local_features("VH",near.reshape(-1,9),None,values.reshape(-1,384).astype(float))
    assert joined.shape==(sites.size,406)
    med=joined[:,402:404]
    pred=np.stack([joined@w+b for w,b in heads]).mean(0)
    delta=np.stack([np.zeros_like(med),med,pred]).reshape(3,len(z),2,2)
    return np.stack([move(sites,n,step) for step in quantize(delta)]),joined

def main():
    v03,prior,raw,fit,verify,*taps=parents()[:9]
    assert v03==V03 and read(verify)["fit"]==fit and read(verify)["methods"].count("VH")==1
    assert read(prior)["manifest"]==read(raw)["manifest"]==LOCK and read(raw)["source"]==prior
    heads=[];hashes={}
    for p in sorted(read(fit)["index"]):
        with np.load(parent_file(fit,p+".models.npz")) as f:
            w,b=f["VH.weight"],f["VH.bias"]
            assert w.shape==(406,2) and b.shape in ((1,2),(2,))
            heads.append((w,b))
            hashes[p]=sha(w.tobytes()+b.tobytes())
    assert len(heads)==6
    lookup={read(q)["side"]:q for q in taps}
    counts=[]
    for p in CATS:
        refs,rows=samples(p)
        ids=[r["id"] for r in rows]
        for low,high in SCALES:
            expired()
            src=read(prior)["index"][p]
            a,x,first=view(src,low,rows,"g2")
            b,y,last=view(src,high,rows,"far32")
            n=high//14
            z=.5*(resize(a,n,"near")+b)
            joint=select(z.reshape(len(z),-1),n,"far32").positions
            s=np.clip(.5*(x+y),x-1.5,x+1.5)
            t=s[:16].max()
            with np.load(parent_file(prior,f"{p}.{low}.npz")) as old:
                for k,u in dict(first=first,high=last,shape50=joint,x=x,y=y,s=s,flag=s>t,need=gate(x,t,"r15")).items():
                    np.testing.assert_array_equal(u,old[k])
            data=dict(flag=s>t,need=gate(x,t,"r15"),fixed=y>y[:16].max(),ids=ids)
            for side in (low,high):
                q=lookup[side]
                rec=read(q,p+".json")
                assert rec["ids"]==ids and rec["source"]==src and read(q)["manifest"]==LOCK
                with np.load(parent_file(q,p+".npz")) as f:
                    v=f["values"]
                    assert sha(v.tobytes())==rec["features"]
                    if side==low:
                        np.testing.assert_array_equal(f["sites"],first)
                        loc,joined=locate(a,v,first,side//14,heads)
                        with np.load(parent_file(raw,f"{p}.{low}.npz")) as old:
                            np.testing.assert_array_equal(joined,old["joined"][:,:406])
                            for j,name in enumerate(HEADS[:2]):
                                np.testing.assert_array_equal(loc[j],old[name])
                        data["first"]=loc
                    else:
                        np.testing.assert_array_equal(f["sites"],np.concatenate([last,joint],axis=1))
                        data["high"]=locate(b,v[:,:2],last,n,heads)[0]
                        data["shape50"]=locate(z,v[:,2:],joint,n,heads)[0]
            np.savez_compressed(OUT/f"{p}.{low}.npz",**data)
            counts.append(dict(product=p,low=low,high=high,dev=len(ids)-16,first_regression=joined.size,alert=data["flag"][16:].sum()))
    table("checks.csv",counts)
    save("summary.json",dict(prior=prior,raw=raw,manifest=LOCK,taps=lookup,fit=fit,verify=verify,weights=hashes,
        scales=SCALES,heads=HEADS,views=VIEWS,sub=SUB,method="Six fixed VH continuous estimates averaged before quantization"))
if __name__=="__main__":
    main()
