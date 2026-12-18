"""Read P21d raw endpoint ranks, recompute all five support levels for the crossed check."""
import numpy as np
from ss_compute import s,ts,INDEX,groups,ARMS,RISK,TOL,require


def parent():
    old=ts.open_results()
    res=np.zeros((len(ARMS),len(ts.LEVELS),4096),bool)
    for j,i in enumerate(INDEX):
        left=old.bank.get(RISK,old.low_columns[i],'permutations')
        right=old.bank.get(RISK,old.high_columns[i],'permutations')
        high=(right[:,:,0]-left[:,:,0]>TOL).all((-2,-1))
        low=(left[:,:,1]-right[:,:,1]>TOL).all((-2,-1))
        res[j]=high&low
    require(np.array_equal(res[:,:,1:].sum(-1),old.random_all[INDEX]),'signed P21d shared counts')
    return res


if __name__=='__main__':
    checked=parent()
    print(ts.LEVELS)
    for group,ids in groups().items():
        x=checked[ids].sum(0)
        print(group,x[:,0],(x[:,1:]>=x[:,:1]).sum(1))
