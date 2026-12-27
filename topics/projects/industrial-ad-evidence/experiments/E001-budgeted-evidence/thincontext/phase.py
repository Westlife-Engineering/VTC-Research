"""DINO20c. Post-hoc overlap of two disjoint, permanently visible KV phases."""
import numpy as np
from evidence.verify import groups,mask_cells
from scorecard import table


def design(values,products,fixed="fixed",shift="shift"):
    rng=np.random.default_rng(99003)
    dimensions=("m14","roc05","micro","hit","both")
    mass=[];diffs=[];perms=[];terms=[]
    for i,p in enumerate(products):
        rows,_,g,_=groups(p)
        tiny=g["pos"][g["tiny"][g["pos"]]]
        masks=mask_cells([rows[j] for j in tiny],64)
        sectors=masks.reshape(len(tiny),32,2,32,2).sum((1,3)).reshape(-1,4)
        assert np.array_equal(sectors.sum(1),masks.sum(1))
        contrast=(sectors[:,0]-sectors[:,3])/sectors.sum(1)
        dif=np.stack([values[fixed][i][z].astype(float)-values[shift][i][z].astype(float)
                      for z in dimensions],axis=1)
        mass.append(contrast)
        diffs.append(dif)
        perms.append(np.stack([rng.permutation(contrast) for _ in range(4096)]))
        for tag,sel in (("fixed",contrast>0),("shift",contrast<0),("equal",contrast==0)):
            if sel.any():
                terms.append(dict(product=p,preference=tag,n=int(sel.sum()),mass=contrast[sel].mean(),
                    **dict(zip(dimensions,dif[sel].mean(0),strict=True))))
    bias=np.concatenate(mass)
    delta=np.concatenate(diffs)
    shuffled=np.hstack(perms)
    profile=[]
    for mode in ("preference","fraction"):
        w,ww=(np.sign(bias),np.sign(shuffled)) if mode=="preference" else (bias,shuffled)
        denom=abs(w).sum()
        assert np.allclose(abs(ww).sum(1),denom) and denom>0
        mixed=ww@delta/denom
        for j,z in enumerate(dimensions):
            centered=w@delta[:,j]/denom
            null=mixed[:,j]
            lo,hi=np.percentile(null,[2.5,97.5])
            profile.append(dict(contrast=mode,outcome=z,prefer_fixed=(w>0).sum(),prefer_shift=(w<0).sum(),
                equal=(w==0).sum(),mean_fixed_minus_shift=delta[:,j].mean(),
                diff_prefer_fixed=delta[w>0,j].mean(),diff_prefer_shift=delta[w<0,j].mean(),
                aligned=centered,permuted=null.mean(),permuted_lo=lo,permuted_hi=hi,
                minus_null=centered-null.mean()))
    table("phase.csv",profile)
    table("by_phase.csv",terms)
