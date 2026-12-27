"""N02. Subtract recurring high responses using a disjoint template cohort."""
import numpy as np
from concordance.evaluate import evaluate,select
from concordance.rank import transform


def subtract(x):
    template=x[:8].mean(0)
    return x-template


def build(a,b,alt,k):
    u,f=transform(a)
    v,g=transform(b)
    maps=dict(b20=b,b16=a,mean=(a+b)/2,rank=np.minimum(u,v),minimum=np.minimum(a,b),
              center=np.minimum(f,g),b20_center=g)
    for tag,l,r in (("mag",a,b),("rank",u,v),("center",f,g)):
        base=np.minimum(l,r)
        prior=base[:8].mean(0)
        maps.update({tag+"_joint":base-prior,tag+"_rot":base-prior[::-1],
                     tag+"_pre":np.minimum(subtract(l),subtract(r)),tag+"_b16":subtract(l),
                     tag+"_b20":subtract(r),tag+"_mean":subtract((l+r)/2)})
    out={}
    for key,x in maps.items():
        ix,val=select(x,k)
        if key.startswith("rank"):
            val=np.take_along_axis(x,ix,axis=1).mean(1)
        out[key]=ix,val
    return out


if __name__=="__main__":
    evaluate(build,trim=8)
