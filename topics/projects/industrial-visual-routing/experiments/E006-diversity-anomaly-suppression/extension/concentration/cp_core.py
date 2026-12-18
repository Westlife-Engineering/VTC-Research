"""Exact two-stage switching with risk fixed and the concentration threshold variable."""
import numpy as np
import cp_data as cd
from cp_data import (DS,V,M,K,R,p,s,ev,prev,hf,co,pr,hc,study,require,TOL,REF,scan,run_dir,
                     NAMES,PAIRS,DIRECTIONS,COLUMNS,GATES,BATCH,CHUNKS,cm)
import rp_summary as reduction
from collections import Counter

DIRECTION=('concentrated','diffuse')
PANEL=(*reduction.PANEL,'new24','new_full','improve_H','full_improve_H')
LIMITS=('base','gated')


def design(group,cov,i):
    """L, W as static columns. H is fixed within the sweep and never sees the response matrix."""
    x={}
    for d in DS:
        x[d]={}
        for cat,(_,_,y,c,t,_,a,b)in group[d].items():
            u=cov['cal',d]['trigger'][i,a]
            v=cov['test',d]['trigger'][i,b]
            x[d][cat]=(u,v,y,c,t,None,a,b)
    return x


def restrict(x,coords,start,stop):
    lo,hi=COLUMNS[start:stop].T
    result={}
    for d in DS:
        actual={}
        for cat,(h,k,y,c,t,_,a,b) in x[d].items():
            def swap(m,g):
                left,right=m[:,lo],m[:,hi]
                return np.column_stack((left,np.where(g[:,None],right,left)))
            actual[cat]=(coords['cal',d][a],coords['test',d][b],y,swap(c,h),swap(t,k),None,a,b)
        result[d]=actual
    return result


def order(n):
    left=np.arange(n,dtype=np.int32)
    return np.r_[left,left+n],np.r_[left+n,left]


def ends(ct,rank,n,baseline):
    require(np.array_equal(ct[:n,0],ct[n:,-1])and np.array_equal(ct[:n,-1],ct[n:,0])and
     np.array_equal(ct[:n,-1],baseline[:,:7])and
     np.allclose(rank[:n,-1],baseline[:,7:],atol=TOL,rtol=0)and
     np.allclose(rank[:n,0],rank[n:,-1],atol=TOL,rtol=0)and
     np.allclose(rank[:n,-1],rank[n:,0],atol=TOL,rtol=0),'gated/fixed extremes')


def wrt_gate(d,counts,rank,ix,n):
    """Compare W(u) to always switching on H, with independent cutoffs."""
    def advantage(x,method):
        gate=x[:n,0,None]
        return method(x,np.vstack((gate,gate)))
    if d==K:
        return advantage(rank[:,:,1],lambda a,b:a>b+TOL)[:,ix]
    c=advantage(counts[:,:,0],np.greater)&advantage(counts[:,:,1],np.less_equal)
    v=advantage(rank[:,:,0],lambda a,b:a>=b-TOL)
    return (c&v)[:,ix]


def omission_ids(v):
    masks=(~pr.rs.ok(v)).astype(np.uint16)
    return np.sum(masks*(np.uint16(1)<<np.arange(masks.shape[1],dtype=np.uint16)),1,dtype=np.uint16)


def pack_diagnostics(out,chosen,raw,shared,sizes,lo,hi,counts,ranks,ref):
    """Retain failure masks for each deletion, rather than duplicating full product margins."""
    ix={d:np.searchsorted(sizes[d],shared)for d in DS}
    axes={hf.SIGNALS[1]:(shared,sizes,ix)}
    panel=chosen
    result=co.intersection(raw[0],axes,raw[1],panel,lo,hi,1,counts,ranks,ref)
    for d in (V,M):
        x=result.pop(d+'_held')
        result[d+'_failure']=omission_ids(x)
        require(np.array_equal(ev.pop(result[d+'_failure'].astype(np.uint32)),
              x.shape[1]-result[d+'_retained']),'deletion masks')
    out.update(result)


def both_axes(view,grid,ref,fixed,exact,a,b,spot):
    z,native,ix,coords=grid
    n=b-a
    lo,hi=order(n)
    data=restrict(view,coords,a,b)
    rounded={d:hf.rounded(data[d])for d in DS}
    scores,ranks,levels,packed={},{},{},{}
    outputs={}
    stats=Counter(states=len(z)*len(lo))
    improves=np.ones((len(lo),len(z)),bool)
    for d in DS:
        counts,rv=co.part(data[d],lo,hi,1,native[d],spot)
        q,mv=co.part(rounded[d],lo,hi,1,native[d],spot)
        require(np.array_equal(counts[:,:,[5,6,3,4]],q[:,:,[0,1,3,4]])and
                np.array_equal(q[:,:,5:7],q[:,:,:2]),'rounded counts')
        rank=np.concatenate([rv,mv],axis=2)
        ends(counts,rank,n,fixed[d][COLUMNS[a:b,0]])
        if d==K:
            parts=[]
            for j,left in enumerate((data,rounded)):
                y,_,_,weights,nums,den=exact[j]
                _,risk,label,_,test,_,_,order_k=next(iter(left[d].values()))
                require(np.array_equal(y,label>0)and np.array_equal(order_k,np.arange(len(label))),'K order')
                mask,near,changed=co.exact(ref[d]['ap'][j],rank[:,:,1+3*j],native[d],lo,hi,1,
                                              (y,risk,test,weights,nums,den))
                parts.append(mask)
                stats['ties'+str(j)]=near
                stats['flips'+str(j)]=changed
            mask=np.stack(parts,-1)
        else:
            mask=p.levels(ref[d],counts,rv,mv)
        scores[d]=counts
        ranks[d]=rank
        levels[d]=mask
        packed[d]=p.pack(mask,d)
        outputs[d+'_counts']=counts
        outputs[d+'_rank']=rank
        outputs[d+'_first'],outputs[d+'_values']=p.compressed_runs(mask)
        improves&=wrt_gate(d,counts,rank,ix[d],n)
    panel=p.joined(packed,ix).transpose(1,2,0)
    joint=levels[K][:,ix[K],0].copy()
    for d in (V,M):
        joint&=levels[d][:,ix[d],0]&levels[d][:,ix[d],3]
    for j,key in enumerate(ev.GROUPS.values()):
        require(np.array_equal((joint&key)==key,(panel[:,:,j]&1)>0),'original masks')
    require(np.array_equal((panel&p.BOTH)==p.BOTH,panel==p.ALL),'twelve readings')
    outputs['joint_first'],outputs['joint_values']=p.compressed_runs(
                      np.concatenate((panel,joint[:,:,None]),axis=-1))
    pack_diagnostics(outputs,panel,(data,joint),z,native,lo,hi,scores,ranks,ref)
    H24=joint[:n,0]==ev.FULL
    full=outputs['diagnoses'][:,-1]
    Hfull=np.zeros(n,bool)
    all_full=np.zeros_like(improves)
    line,pos=outputs['line'],outputs['state']
    all_full[line,pos]=full
    Hfull[:]=all_full[:n,0]
    require(np.array_equal(all_full[:n,0],all_full[n:,-1]) and
           np.array_equal(H24,joint[n:,-1]==ev.FULL)and
           not np.any(joint[:n,-1]==ev.FULL)and not np.any(joint[n:,0]==ev.FULL),'decision endpoints')
    # Only changes larger than one floating representation are used for the auxiliary H comparisons.
    added=np.stack(((joint==ev.FULL)&~np.tile(H24,2)[:,None],all_full&~np.tile(Hfull,2)[:,None],
                     improves,all_full&improves),axis=-1)
    outputs['extra_first'],outputs['extra_values']=p.compressed_runs(added)
    return outputs,stats


def spans(f,size,a,b):
    n=b-a
    base=reduction.compact({**f,**{d+'_held':dummy(f[d+'_failure'],r)
                          for d,r in ((V,12),(M,15))}},2*n,size)
    start=f['extra_first']
    add=f['extra_values']
    more=prev.segments(add,start,size)
    extra=np.zeros((n*2,4),np.int32)
    np.add.at(extra,(more[:,0],more[:,1]),more[:,3]-more[:,2]+1)
    more[:,1]+=len(reduction.PANEL)
    cuts=np.vstack((base['segments'],more))
    counts=np.column_stack((base['counts'],extra))
    require(np.array_equal(counts[:,:-4],base['counts'])and
            np.all(extra[:,0]<=counts[:,PANEL.index('raw')]) and
            np.all(extra[:,1]<=counts[:,PANEL.index('spare_iso_omit')]),'extra spans')
    return counts,cuts


def dummy(fail,num):
    # Re-expand only the pass/fail predicate expected by the span reducer.
    good=(fail[:,None]&(np.uint16(1)<<np.arange(num,dtype=np.uint16)))==0
    return np.stack((good,np.zeros_like(good),np.zeros_like(good)),-1)


def block(view,grid,ref,fixed,exact,a,b,spot=False):
    f,stats=both_axes(view,grid,ref,fixed,exact,a,b,spot)
    counts,cuts=spans(f,len(grid[0]),a,b)
    f['counts']=counts
    f['spans']=cuts
    stats.update(dict(zip(PANEL,counts.sum(0).tolist(),strict=True)))
    return f,dict(stats)
