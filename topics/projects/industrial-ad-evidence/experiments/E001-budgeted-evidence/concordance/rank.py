"""N01. Cross-layer spatial concordance in the same object."""
import numpy as np
from scipy.stats import rankdata
from concordance.evaluate import evaluate, select


def transform(x):
    r=rankdata(-x,axis=1,method="average")
    n=x.shape[1]
    rank=-np.log(r/n)
    excess=np.maximum(0,x-np.median(x,axis=1,keepdims=True))
    return rank,excess


def concordance(a,b,alt,k):
    u,f=transform(a)
    v,g=transform(b)
    same=np.minimum(u,v)
    opposite=np.minimum(u,v[:,::-1])
    other=np.minimum(u,v[alt])
    mag=(f+g)/2
    values=dict(b20=b,b16=a,mean=(a+b)/2,minimum=np.minimum(a,b),rank=same,rank_rot=opposite,
                rank_other=other,rank_self=v,b20_center=g,b16_center=f,mean_center=mag,
                minimum_center=np.minimum(f,g),min_rot=np.minimum(f,g[:,::-1]),min_other=np.minimum(f,g[alt]),
                weighted=mag*same,weight_rot=mag*opposite,weight_other=mag*other,
                weight_self20=mag*v,weight_self16=mag*u)
    ans={name:select(x,k) for name,x in values.items()}
    ans["means"]=(None,(ans["b20"][1]+ans["b16"][1])/2)
    ans["means_center"]=(None,(ans["b20_center"][1]+ans["b16_center"][1])/2)
    return ans


if __name__=="__main__":
    evaluate(concordance)
