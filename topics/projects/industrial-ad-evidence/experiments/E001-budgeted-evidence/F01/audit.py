"""Independent lexical reconstruction from raw 3B letter outputs; no fitting."""
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from common import OUT, expired, parent_file, read_jsonl, save, sha
from contrast.score import P
from evidence.verify import groups,mask_pixels
from roles.data import load_rgb
from F01.lock import load
from scorecard import parents,read,table


def inverse(v):
    z=np.asarray(v["z"],float)
    # Undo the printed letter assignment row by row.
    a=np.stack([np.roll(row,-i) for i,row in enumerate(z)])
    return a[:,:8]-a[:,8:]


def patch(rgb,w):
    small=rgb.resize((392,392),Image.Resampling.BICUBIC)
    y,x=divmod(int(w[0]),14)
    value=np.asarray(small)[y*28:y*28+56,x*28:x*28+56]
    pix=Image.fromarray(value).resize((224,224),Image.Resampling.BICUBIC)
    return value.astype(float),sha(pix.tobytes())


def main():
    lock,results,a,b=parents()[:4]
    names=read(lock)["methods"]
    codes=read(lock)["questions"]["codes"]
    observations={q["id"]:q for job in (a,b) for q in read_jsonl(parent_file(job,"observations.jsonl"))}
    library={q["key"]:q for job in (a,b) for q in read_jsonl(parent_file(job,"templates.jsonl"))}
    original=pd.read_csv(parent_file(results,"geometry.csv"))
    lexical=pd.read_csv(parent_file(results,"semantic.csv"))
    sums=Counter()
    records=[]
    events=[]
    nchecked=0
    fullchecks=0
    for p in P:
        expired()
        z=load(lock,p+".npz")
        rows,h,g,ref=groups(p)
        support=[load_rgb(u) for u in ref]
        vals=[]
        for i,r in enumerate(rows+h):
            out=observations.pop(r["id"])
            pair=[]
            for j,(w,q) in enumerate(zip(out["win"],out["obs"],strict=True)):
                u=library[q["ref"]]
                if i<2 or i%19==0:
                    raw,key=patch(load_rgb(r),w)
                    assert key==q["sha"]
                    candidates=[patch(im,w) for im in support]
                    expected=[((x-raw)**2).sum() for x,_ in candidates]
                    np.testing.assert_array_equal(q["rgb"],expected)
                    assert candidates[np.argmin(expected)][1]==u["sha"]
                    fullchecks+=1
                decoded=inverse(q)-inverse(u)
                np.testing.assert_array_equal(decoded,z["raw"][i,j])
                d=decoded.mean(0)
                np.testing.assert_allclose(d,z["delta"][i,j],rtol=0,atol=1.e-12)
                pair.append(d)
                nchecked+=1
            vals.append(pair)
        v=np.asarray(vals)
        delta=v.max(-1)
        base=z["values"][:,:,names.index("b20")]
        fused=base*delta[:16].std()+delta*base[:16].std()
        for k,x in (("peak",delta),("b20+peak",fused)):
            np.testing.assert_array_equal(z["choice"][:,names.index(k)],(x[:,1]>x[:,0]))
        for i in g["pos"]:
            r=rows[i]
            y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
            counts=[]
            for w in z["win"][i]:
                row,col=divmod(int(w[0]),14)
                yy=(y+.5)*14
                xx=(x+.5)*14
                counts.append(int(((yy>=1024*row)&(yy<1024*(row+2))&(xx>=1024*col)&(xx<1024*(col+2))).sum()))
            t=np.array(counts)>0
            code=Path(r["path"]).name.split("_NG_")[-1].split("_")[0]
            for k in names:
                s=z["choice"][i,names.index(k)]
                sums[k]+=int(t[s])
            if t.sum()!=1:
                continue
            u=t.argmax()
            obs=v[i,u]-v[i,1-u]
            obs-=obs.mean()
            dec=z["raw"][i,u]-z["raw"][i,1-u]
            dec-=dec.mean(1,keepdims=True)
            for j,name in enumerate(["all",*range(9)]):
                current=obs if j==0 else dec[j-1]
                c=codes.index(code)
                events.append(dict(product=p,code=code,answer=str(name),signal=current[c],
                                   **dict(zip(codes[:-1],current))))
    assert not observations and nchecked==1548
    visible=original[(original["product"]=="all")&(original.scope=="visible")]
    assert all(sums[r["arm"]]==r["hit"] for r in visible.to_dict("records"))
    frame=pd.DataFrame(events)
    # Exact permutation mean/variance from doubly centred assignment costs.
    for answer,entries in frame.groupby("answer"):
        for skip in ["none",*P,*codes[:-1]]:
            part=entries[(entries["product"]!=skip)&(entries["code"]!=skip)]
            emp=ex=var=0.
            for p,s in part.groupby("product"):
                mat=s[s["code"].tolist()].to_numpy()
                emp+=np.trace(mat)
                ex+=mat.mean()*len(mat)
                centered=mat-mat.mean(1,keepdims=True)-mat.mean(0,keepdims=True)+mat.mean()
                if len(mat)>1:
                    var+=(centered**2).sum()/(len(mat)-1)
            n=len(part)
            if skip=="none" and answer in ("all","0"):
                name="delta" if answer=="all" else "single"
                row=lexical[(lexical.arm==name)&(lexical.scope=="hard")&(lexical.group=="all")].iloc[0]
                np.testing.assert_allclose([emp/n,ex/n],[row["mean"],row["expected"]],atol=1.e-10)
            records.append(dict(answer=answer,exclude=skip,n=n,mean=emp/n,null=ex/n,diff=(emp-ex)/n,
                                sd=np.sqrt(var)/n,z=(emp-ex)/np.sqrt(var) if var else None))
    table("deletion.csv",records)
    save("summary.json",dict(inputs=parents(),windows=nchecked,rgb=fullchecks,arms=len(names),
           hard=len(frame)//10,skip="Remove product or code, recompute within-product permutation law."))


if __name__=="__main__":
    main()
