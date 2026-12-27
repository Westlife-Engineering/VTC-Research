"""F01Lb. RGB residual morphology and visual comparators. No type annotations."""
import numpy as np
from PIL import Image
from common import OUT, expired, parent_file,read_jsonl,save,sha
from contrast.score import P
from evidence.verify import load_map
from F01.lock import load
from semanticpair.cards import crop
from roles.data import load_rgb
from scorecard import parents,read

NAMES=["signed","rms","max","participation","radius","elongation","gradient","smooth"]


def morph(d):
    diff=np.linalg.norm(d,axis=2)
    mass=diff.sum()
    w=diff/max(mass,1.e-12)
    coords=np.indices(w.shape).reshape(2,-1).astype(float)
    center=coords@w.ravel()
    z=coords-center[:,None]
    cov=(z*w.ravel())@z.T
    e0,e1=np.linalg.eigvalsh(cov)
    energy=(diff**2).mean()
    grad=sum((np.diff(diff,axis=i)**2).mean() for i in (0,1))
    block=diff.reshape(14,4,14,4).mean(axis=(1,3))
    return np.array([d.mean(),np.sqrt(energy),diff.max(),diff.mean()**2/(energy+1.e-12),
                     np.sqrt(max(0,e0+e1)),(e1-e0)/(e0+e1+1.e-12),
                     grad/(energy+1.e-12),np.mean(block**2)/(energy+1.e-12)])


def main():
    lock,a,b,c12=parents()[:4]
    observations={q["id"]:q for job in (a,b) for q in read_jsonl(parent_file(job,"observations.jsonl"))}
    m=read(lock)["methods"]
    total=0
    for p,src in zip(P,read(c12)["sources"],strict=True):
        expired()
        assert src in parents()
        name,side,rows,h,g,names,mat=load_map(src)
        assert name==p and side==392
        from common import product_rows
        ref=[load_rgb(r).resize((392,392),Image.Resampling.BICUBIC)
             for r in product_rows(p,"extra",roles=("extra",))["extra"]]
        z=load(lock,p+".npz")
        forms=[]
        for i,r in enumerate(rows+h):
            v=observations.pop(r["id"])
            image=load_rgb(r)
            vectors=[]
            for w,q in zip(v["win"],v["obs"],strict=True):
                rgb=crop(image,w)
                assert sha(rgb.resize((224,224),Image.Resampling.BICUBIC).tobytes())==q["sha"]
                y,x=divmod(w[0],14)
                box=(28*x,28*y,28*(x+2),28*(y+2))
                reference=ref[int(np.argmin(q["rgb"]))].crop(box)
                d=np.asarray(rgb,float)-np.asarray(reference,float)
                assert (d*d).sum()==min(q["rgb"])
                vectors.append(morph(d))
                total+=1
            forms.append(vectors)
        win=z["win"]
        visual=np.concatenate([np.sort(mat[:,names.index(k+".raw.eight")][np.arange(len(win))[:,None,None],win],
                                         axis=-1) for k in ("16","20")],axis=2).astype(float)
        np.testing.assert_array_equal(visual[:,:,-2:].mean(2),z["values"][:,:,m.index("b20")])
        np.savez_compressed(OUT/(p+".npz"),morph=np.asarray(forms),visual=visual,ids=z["ids"])
        print(p,total,flush=True)
    assert not observations and total==1548
    save("summary.json",dict(inputs=parents(),features=NAMES,windows=total))


if __name__=="__main__":
    main()
