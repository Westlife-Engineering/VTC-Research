"""P56 original runs and every complete state on the two full P47 controls."""
import numpy as np
import pr_grid as u
from ua_probe import lane,compare


def prior_count(risk):
    return len(u.HISTORY_LINES)*u.WIDTH*u.STATE_COUNT


def cube_count(risk):
    return 0


def cube_proofs():
    return {}


class Witness:
    def __init__(self,prior,cube):
        self.prior=prior
        self.key=None
        self.matches=self.cube_matches=0

    def __call__(self,key,level,axis,row):
        if self.key!=key:
            self.key=key
            self.old=u.previous.read(self.prior,(key,0,u.base.WIDTH))
            u.require(u.mixture.same_bits(axis,self.prior[2][key]),'P56 raw risk axis')
        for old,new in u.HISTORY_LINES:
            a=lane(row,level,new,len(axis),len(u.TRIPLES),level)
            b=lane(self.old,level,old,len(axis),len(u.base.TRIPLES),0)
            compare(a,b,'P56 shared P47 raw states')
            self.matches+=len(axis)
