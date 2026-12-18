"""P55 intersections with both individual scans, including every run boundary."""
import numpy as np
import js_grid as u
from ua_probe import lane, compare


def prior_count(key):
    return u.WIDTH*u.STATE_COUNT*sum(len(x)for x in u.OLD_LINES.values())


def cube_count(key):
    return 0


def cube_proofs():
    grids={name:r.open_grid()for name,r in u.PARENTS.items()}
    for ph,d in u.SPLITS:
        sfx=f'-{ph}-{d}'
        for k in (*u.RISK,'masks','CP31','CP30'):
            u.require(u.mixture.same_bits(grids['P52'][2][k+sfx],grids['P53'][2][k+sfx]),'joint axes')
    return grids


class Witness:
    def __init__(self,prior,cube):
        self.grids=cube
        self.cache={}
        self.matches=self.cube_matches=0

    def __call__(self,key,level,axis,row):
        u.require(np.array_equal(axis,u.AXIS),'P55 discrete axis')
        for name,r in u.PARENTS.items():
            if (name,key)not in self.cache:
                self.cache[name,key]=r.read(self.grids[name],(key,0,u.WIDTH))
            for old,new in u.OLD_LINES[name]:
                a=lane(row,level,new,len(axis),len(u.TRIPLES),level)
                b=lane(self.cache[name,key],level,old,len(axis),len(r.u.TRIPLES),0)
                compare(a,b,'P55 '+name)
                self.matches+=len(axis)
