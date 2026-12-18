"""Boundary checks against P28. Re-read every overlapping state and validate three-action branches."""
import numpy as np
import tri_data as td
import tri_engine as te
from tri_data import (cp,cc,cd,co,DS,V,M,K,CHOICES,TOL,TRIPLES,CHUNKS,require,load,digest,
                      hashfile,run_dir,keyname,install,REF,ORIGINAL,p,COUNT)


def evidence(stamp):
    data=td.inputs(stamp)
    prior=cp.cr.check()
    reduced=load(cp.BUNDLE/'accepted.json')
    require(reduced['spec']==cp.spec(prior),'P28 outcomes')
    return data,cp.masks.read(prior),reduced


def build(evidence,i,j):
    (_,prev,bags,x,static,ref,exact),bank,reduced=evidence
    key=keyname(i,j)
    k=cp.KEYS.index(key)
    grid=cd.grid(bags,i,j)
    root,art,z,axes=cp.ab(prev['stamp'],key,prev['grid'][key])
    require(np.array_equal(z,grid[0])and all(np.array_equal(axes[d],grid[1][d])for d in DS),'P28 boundaries')
    _,used=cp.support(k,bank)
    n=used[0,0]
    require((used.sum(0)==n).all()and used.shape==(2,len(z))and n==sum(
                  int(bags[ph,d]['trigger'][i].sum())for ph,d in cp.masks.ORDER),'H count')
    center=(np.minimum(used,n-used)*20>=n)
    data=cc.design(x,bags,i)
    old=(root,art,cp.read(key,reduced))
    return (data,grid,ref,static,exact),center,used,old


def prior_indices(a,b):
    return [(i-a,td.INDEX[i]) for i in range(a,b)if td.INDEX[i]>=0 and td.FIRST[i]==i]


def check_match(f,a,b,old):
    root,art,base=old
    shared=prior_indices(a,b)
    if not shared:
        return 0
    n=b-a
    for start,end in cd.CHUNKS:
        rows=[(a1,x)for a1,x in shared if start<=x<end]
        if not rows:
            continue
        j,prior=np.array(rows).T
        selected=np.r_[j,j+n]
        before=np.r_[prior-start,prior-start+(end-start)]
        _,source=cp.piece(root,art,start,end)
        with source:
            for d in DS:
                for term in ('counts','rank'):
                    key=d+'_'+term
                    z=source[key][before]
                    w=f[key][selected]
                    require(np.array_equal(w,z)if term=='counts'else np.allclose(w,z,rtol=0,atol=TOL),
                            'axis overlap '+key)
            for r,pos in zip(selected,before,strict=True):
                ix=f['line']==r
                iy=source['line']==pos
                for key in ('state','diagnoses',V+'_failure',M+'_failure'):
                    require(np.array_equal(f[key][ix],source[key][iy]),'P28 decisions '+key)
        require(np.array_equal(f['counts'][selected,:len(ORIGINAL)],np.concatenate(
                   [base['counts'][k,prior,:len(ORIGINAL)]for k in (0,1)])),'nested comparisons')
    return len(shared)


def smoke(bag):
    first=td.NUM[cd.PROBE+(cd.PROBE[0],)]
    anchor=td.NUM['X_RO_2_FO','X_RO_8_FR','X_RO_2_FO']
    groups=[(2,29,anchor),(3,47,first),(12,14,COUNT-1),(1,41,len(td.catalog())*225+6)]
    for i,j,x in groups:
        a,b=next((a,b)for a,b in CHUNKS if a<=x<b)
        params,inside,used,old=build(bag,i,j)
        f,stats=te.block(*params,a,b,inside,True)
        prior=check_match(f,a,b,old)
        print(keyname(i,j),a,b,stats['states'],prior,'bounds',flush=True)


if __name__=='__main__':
    install()
    smoke(evidence('probe'))
