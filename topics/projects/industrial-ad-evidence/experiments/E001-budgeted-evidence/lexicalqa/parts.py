"""NG01 signed scores. First difference is a causal BPE split, not a whitespace word."""
import numpy as np


def segment(paths,lengths,shared,periods):
    assert shared<min(lengths)
    pieces={name:np.zeros((2,2)) for name in (
        "first","tail","text","per","end","with_end","per_end","strip","specific","opening")}
    for i in (0,1):
        a,b=paths[i]
        assert a["logp"][:shared]==b["logp"][:shared] and a["pred"][:shared+1]==b["pred"][:shared+1]
        for j,r in enumerate((a,b)):
            z=np.asarray(r["logp"])
            assert len(z)==lengths[j]+1 and np.isfinite(z).all() and z.max()<=0
            stop=lengths[j]-int(periods[j])
            terms=dict(first=z[shared],tail=z[shared+1:-1].sum(),text=z[:-1].sum(),per=z[:-1].mean(),
                       end=z[-1],with_end=z.sum(),per_end=z.mean(),strip=z[:stop].sum(),
                       specific=z[shared:-1].mean(),opening=z[0])
            for name,value in terms.items():
                pieces[name][i,j]=value
        gap=a["score"][shared]-b["score"][shared]
        assert np.isclose(gap,a["logp"][shared]-b["logp"][shared],rtol=0,atol=1e-11)
    return pieces


def direction(z):
    x=z[0,0]-z[0,1]
    y=z[1,1]-z[1,0]
    return dict(x=float(x),y=float(y),d=float((x+y)/2),both=int(x>0 and y>0),
                reversed=int(x<0 and y<0),correct=int(x>0)+int(y>0),equal=int(x==0)+int(y==0),
                bias=float(abs(x-y)/2))


def measure(paths,lens,n,periods):
    matrices=segment(paths,lens,n,periods)
    out={k:direction(v) for k,v in matrices.items()}
    assert np.allclose(matrices["text"]-matrices["first"]-matrices["tail"],
                      (matrices["text"]-matrices["first"]-matrices["tail"])[:,:1],rtol=0,atol=1e-11)
    for name in ("x","y","d"):
        assert abs(out["first"][name]+out["tail"][name]-out["text"][name])<1e-10
        assert abs(out["text"][name]+out["end"][name]-out["with_end"][name])<1e-10
    return out
