"""Pointwise decisions, full support and readings at 18,720 historical cells."""
import numpy as np
import cc_grid as u
from ua_probe import lane,POINT

CUBE_CASES=()


def prior_count(risk):
    return u.WIDTH*len(u.HISTORY_LINES)*u.STATE_COUNT


def cube_count(risk):
    return 0


def cube_proofs():
    return {}


def aligned(new,old,target):
    """Match by exact threshold state, not by ordinal in the complete-only table."""
    for k in ('decisions','conditions'):
        actual=new[k][np.searchsorted(new['change'],np.arange(len(target)),side='right')-1]
        expected=old[k][np.searchsorted(old['change'],target,side='right')-1]
        u.require(np.array_equal(actual,expected),'P52 P47 signed '+k)
    ids=np.flatnonzero(np.isin(target,old['state']))
    u.require(np.array_equal(new['state'],ids),'P52 P47 complete support')
    existing=np.searchsorted(old['state'],target[ids])
    for k in POINT[1:]:
        a,b=new[k],old[k][existing]
        eq=(np.allclose(a,b,atol=1e-14,rtol=0)if k.endswith(('_rank','_minimum'))
            else np.array_equal(a,b))
        u.require(a.shape==b.shape and a.dtype==b.dtype and eq,'P52 P47 original '+k)


class Witness:
    def __init__(self,prior,cube):
        self.source=prior
        self.job=None
        self.matches=0
        self.cube_matches=0

    def __call__(self,key,level,axis,row):
        if self.job!=key:
            self.job=key
            self.old=u.previous.read(self.source,(key,0,u.base.WIDTH))
            self.target=np.searchsorted(self.source[2][key],axis)
            u.require(np.array_equal(axis,u.AXIS)and np.all(np.diff(self.target)>0),'P52 historical cuts')
        for earlier,current in u.HISTORY_LINES:
            new=lane(row,level,current,len(axis),len(u.TRIPLES),level)
            old=lane(self.old,level,earlier,u.base.STATE_COUNT,len(u.base.TRIPLES),0)
            aligned(new,old,self.target)
            self.matches+=len(axis)
