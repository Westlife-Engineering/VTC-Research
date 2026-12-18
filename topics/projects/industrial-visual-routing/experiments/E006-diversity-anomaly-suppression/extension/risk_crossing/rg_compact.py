"""P31 per-direction transitions, reference outcomes, and complete-intersection readouts."""
import numpy as np
import rg_data as g
from rg_data import DS,V,M,K,ev,pr,p,store,require,PANEL,FULL,RAW

WIDE_KEYS=('control','histogram','failed_omit','rules','retained')


def points(f,axis,ix,n):
    size=len(axis['joint'])
    coarse=store.summary.compact(f,n,size)
    line,state=f['line'].astype(np.int32),f['state'].astype(np.int32)
    flag,out=store.flags(f,ix)
    more=store.summary.spans(line,state,flag)
    more[:,1]+=len(store.summary.PANEL)-2
    cuts=np.vstack((coarse['segments'],more))
    cuts=cuts[np.lexsort((cuts[:,2],cuts[:,1],cuts[:,0]))]
    i,j,a,b=cuts.T
    # At -infinity a compound high action is still a real policy. It can pass.
    require(np.all((a>=0)&(b>=a)&(b<size)) and
       np.all((i[1:]!=i[:-1])|(j[1:]!=j[:-1])|(a[1:]>b[:-1]+1))
       and i.max(initial=-1)<n and size<65536,'maximal transitions')
    counts=np.zeros((n,len(PANEL)),np.int32)
    runs=np.zeros_like(counts)
    np.add.at(counts,(i,j),b-a+1)
    np.add.at(runs,(i,j),1)
    full=f['diagnoses'][:,-1]
    require(np.array_equal(coarse['counts'],counts[:,:-2])and np.array_equal(coarse['runs'],runs[:,:-2])
        and np.array_equal(flag.sum(0),counts[:,-2:].sum(0)) and
        counts[:,FULL].sum()==full.sum() and counts[:,RAW].sum()==len(line),'pressure coverage')
    for k in WIDE_KEYS:
        out[k]=coarse[k].astype(np.uint16)
    fixed=axis['fixed']
    bits=np.zeros((n,len(fixed)),np.uint32)
    for slot,x in enumerate(fixed):
        q=(a<=x)&(b>=x)
        np.bitwise_or.at(bits[:,slot],i[q],np.uint32(1)<<j[q].astype(np.uint32))
    out.update(counts=counts.astype(np.uint16),runs=runs.astype(np.uint16),segments=cuts.astype(np.uint16),
         fixed=bits,line=f['line'][full],state=f['state'][full],drop_fp=flag[full,0],drop_both=flag[full,1])
    for d in DS:
        z=ix[d]
        x,y=f[d+'_counts'],f[d+'_rank']
        out[d+'_step'],out[d+'_alarms']=store.runs(x)
        out[d+'_rank']=y[line[full],z[state[full]]]
        out[d+'_counts']=x[line[full],z[state[full]]]
        out[d+'_fixed']=np.concatenate((x[:,z[fixed]],y[:,z[fixed]]),axis=2)
        out[d+'_first'],out[d+'_values']=f[d+'_first'],f[d+'_values']
    out['joint_first'],out['joint_values']=f['joint_first'],f['joint_values']
    out['raw_line'],out['raw_state']=f['line'],f['state']
    return out,{k:store.fingerprint(v)for k,v in f.items()}


def recover(out,a,b,axis):
    n=b-a
    line=out['line'].astype(np.int64)
    state=out['state'].astype(np.int64)
    z=axis['joint']
    require(len(line)==out['counts'][:,FULL].sum()and np.all(line<n)and np.all(state<len(z))
          and np.all(np.diff(line*len(z)+state)>0),'complete trajectory')
    for d in DS:
        points=np.searchsorted(axis[d],z[state])
        q=line*len(axis[d])+points
        loc=np.searchsorted(out[d+'_step'],q,side='right')-1
        require(np.array_equal(out[d+'_alarms'][loc],out[d+'_counts']),'endpoint count '+d)
    for d in (V,M):
        require(pr.rs.ok(out[d+'_minimum']).all(),'deletions '+d)
    bits=out['fixed']
    for j,x in enumerate(axis['fixed']):
        take=state==x
        require(np.array_equal(np.flatnonzero(bits[:,j]&(1<<FULL)),line[take]),'fixed projection')
        for d in DS:
            vals=np.column_stack((out[d+'_counts'][take],out[d+'_rank'][take]))
            require(np.array_equal(vals,out[d+'_fixed'][line[take],j]),'fixed values')
