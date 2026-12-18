"""P30 adaptation of the common summary for pure, unscaled concentration axes."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'operations'))
import axis_summary as common
from common6 import require


def boundaries(stage,t,ex,pop):
    require(stage=='P30','P30 only')
    grid,read=common.ar.source(stage,t,ex,False)
    start=np.empty(pop.n)
    stop=np.empty(pop.n)
    fixed=np.zeros((pop.n,len(t.LEVELS)),bool)
    levels=np.full((len(t.NAMES),len(t.LEVELS)),np.nan)
    width=np.empty(len(t.NAMES),np.int32)
    for j,key in enumerate(t.NAMES):
        left,right=np.searchsorted(pop.axis,[j,j+1])
        sel=slice(left,right)
        require(right-left==grid[key]['states'],'location count')
        x=read(key,['joint','thresholds','fixed_state','line','state','drop_fp','drop_both'])
        require(all(np.array_equal(pop.loc[sel,k],x[field])for k,field in
            enumerate(['line','state','drop_fp','drop_both'],1)),'signed labels')
        v=x['joint']
        state=x['state'].astype(np.int64)
        start[sel]=np.where(state,v[state-1],-np.inf)
        stop[sel]=v[state]
        width[j]=len(v)
        mode,z,c,a=t.SIGNALS[j]
        declared=np.asarray(t.LEVELS)*np.sqrt(1+a*a) if mode!='raw' else np.empty(0)
        require(np.array_equal(x['thresholds'],declared) and
                np.array_equal(x['fixed_state'],np.searchsorted(v,declared)),'registered cut inventory')
        if mode!='raw':
            fixed[sel]=state[:,None]==x['fixed_state'][None]
            levels[j]=declared
    require(np.all(start<stop) and np.isfinite(levels[pop.axis][fixed]).all(),'signed domains')
    return start,stop,fixed,levels,width


def run(verify):
    namespace=dict(vars(common),boundaries=boundaries,SCRIPT=common.SCRIPT+('../risk_blend/rb_paired.py',))
    FunctionType(common.run.__code__,namespace)('P30',verify,False)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    run(parser.parse_args().verify)
