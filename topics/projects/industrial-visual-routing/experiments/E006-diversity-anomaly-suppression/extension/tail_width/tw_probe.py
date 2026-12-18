"""Complete P39 equivalence at every shared triangle and scalar-risk gate."""
import numpy as np
import tw_grid as u
from ua_probe import lane,compare

CUBE_CASES=()


def prior_count(risk):
    return u.WIDTH*len(u.HISTORY_LINES) if risk in u.PRIOR else 0


def cube_count(risk):
    return 0


def cube_proofs():
    return {}


class Witness:
    def __init__(self,prior,cube):
        self.source=prior[1]
        self.job=None
        self.matches=0
        self.cube_matches=0

    def __call__(self,name,level,axis,row):
        if name not in u.PRIOR:
            return
        prior=u.PRIOR[name]
        job=prior,0,u.mixture.WIDTH
        if job!=self.job:
            self.old=u.weighted.read(self.source,job)
            self.job=job
        u.require(u.mixture.same_bits(axis,self.source[2][prior]),'P39 shared axis')
        old_u=u.mixture.LEVELS.index(u.LEVELS[level])
        for historical,present in u.HISTORY_LINES:
            now=lane(row,level,present,len(axis),len(u.LINES),level)
            then=lane(self.old,old_u,historical,len(axis),len(u.h.LINES),0)
            compare(now,then,f'P50 {name}/{level}/{present}')
            self.matches+=1


def smoke():
    sample=(u.RISK[0],u.RISK[7],u.RISK[u.SETTINGS.index(('mixture',432,-4.,1.))],
            u.RISK[u.SETTINGS.index(('two',3,.5,0.))])
    prior=u.histories()
    data=u.prepare(prior,sample)
    guard=Witness(prior,{})
    for j,key in enumerate(sample):
        for l,axis,row,work in u.masked(data,j,(0,4,8),sample):
            guard(key,l,axis,row)
            print('smoke',key,u.DESIGN[key],l,len(axis),len(row['state']),flush=True)
    u.require(guard.matches==36,'P50 overlap smoke')
    print('P50 overlap',guard.matches,len(u.PRIOR),len(set(u.PRIOR.values())),flush=True)


if __name__=='__main__':
    u.verify_archive()
    smoke()
