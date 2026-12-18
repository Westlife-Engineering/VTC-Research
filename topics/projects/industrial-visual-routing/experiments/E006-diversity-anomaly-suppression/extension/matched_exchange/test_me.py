"""P60 small test of stratified assignments and historical controls."""
import numpy as np
import sys
import me_data as m

def synthetic():
    n=42
    risk=np.arange(n)//5
    cp=np.arange(n)%6
    ok=np.arange(n)%3==0
    cal=np.arange(n)<15
    for use in [ok,~ok,ok&False,np.ones(n,bool),np.arange(n)==5]:
        a,b=m.permuted(m.DS[0],6,0,cal,risk,cp,use,19)
        assert len(a)==use.sum()
        for ids in [cal,~cal]:
            sample=np.flatnonzero(ids[a])
            if len(sample):
                assert np.all(np.sort(b[:,sample],axis=1)==a[sample])
                for r in [risk,cp]:
                    center=np.median(r[a[sample]])
                    assert ((r[b[20:,sample]]>=center)==(r[a[sample]]>=center)).all()
    assert len(m.labels(127))==10712
    assert set(m.real_index(127))=={'FR','FO',*m.RULES}
    print('passed synthetic permutation cells')

def pilot():
    for d in m.DS:
        grid,parts,risk,cp,flags=m.grid_context(d)
        original=m.point_ids(d,grid)
        for j,part in enumerate(parts):
            for g in [0,1,2]:
                v,z,info,stats,meta=m.design(d,g,j,part,risk,cp,flags,3)
                assert info.shape==(len(z),5)
                assert len(v)==len(m.labels(3)) and len(stats)==len(v)
                for vector,hit in zip(z,info,strict=True):
                    assert (vector!=v[hit[0]]).sum()==int(hit[4])
        print('inputs',d,len(parts),len(original),risk.shape,cp.shape,flags.shape,flush=True)

if __name__=='__main__':
    synthetic()
    if '--example'in sys.argv:pilot()
