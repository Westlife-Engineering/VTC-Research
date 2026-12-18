"""P54. Compare every shared P52 empirical gate, including duplicate quantiles."""
from functools import lru_cache
import math
import numpy as np
import kb_grid as u
from ua_probe import lane,POINT


@lru_cache(maxsize=1)
def rules():
    return u.cc.labels()


@lru_cache(maxsize=None)
def overlaps(key):
    k=u.RISKS_BY_ID[key]+1
    if k not in (24,96,192):
        return ()
    out=[]
    for j,(risk,t,c,l,b) in enumerate(u.SETTINGS):
        if t not in u.cc.AXIS or b:
            continue
        cp=u.cc.CP31.index(c)
        state=int(np.flatnonzero(u.cc.AXIS==t).item())
        for r in rules():
            if r['low']!=u.base.LOWER[l]:
                continue
            i=r['index']
            if r['feature']=='fixed':
                # At h=0 all choose the high branch. At h=14 all choose the low branch.
                for side in (0,1):
                    h=0 if r['upper']==u.base.UPPER[1-side]else 14
                    out.append((2*j+side,h,risk,cp,i,state))
            elif r['feature']=='swap_'+str(k):
                h=math.ceil(r['threshold'])
                u.require(0<=h<=14,'P52 quantile range')
                out.append((2*j+int(r['choose_fo']=='lt'),h,risk,cp,i,state))
    u.require(len(out)==26*22,'P54 shared rule inventory')
    return tuple(out)


def prior_count(risk):
    return len(overlaps(risk))


def cube_count(risk):
    return 0


def cube_proofs():
    return {}


def check_point(new,h,old,state):
    a=np.searchsorted(new['change'],h,side='right')-1
    b=np.searchsorted(old['change'],state,side='right')-1
    for k in ('decisions','conditions'):
        u.require(new[k][a]==old[k][b],'P52 decisions and conditions')
    left=np.flatnonzero(new['state']==h)
    right=np.flatnonzero(old['state']==state)
    u.require(len(left)==len(right)<=1,'P52 complete support')
    for k in POINT[1:]:
        x,y=new[k][left],old[k][right]
        same=np.allclose(x,y,rtol=0,atol=1e-14)if k.endswith(('_rank','_minimum'))else np.array_equal(x,y)
        u.require(x.dtype==y.dtype and x.shape==y.shape and same,'P52 '+k)


class Witness:
    def __init__(self,prior,cube):
        self.source=prior
        self.matches=self.cube_matches=0

    def __call__(self,key,level,axis,row):
        u.require(level==0 and np.array_equal(axis,u.AXIS),'P54 native axis')
        cache={}
        for i,h,risk,m,j,state in overlaps(key):
            if risk not in cache:
                cache[risk]=u.previous.read(self.source,(risk,0,u.cc.WIDTH))
            new=lane(row,0,i,len(axis),len(u.TRIPLES),0)
            old=lane(cache[risk],m,j,u.cc.STATE_COUNT,len(u.cc.TRIPLES),0)
            check_point(new,h,old,state)
            self.matches+=1
