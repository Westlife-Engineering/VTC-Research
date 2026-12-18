"""P26. Native-axis scans, integer AP comparisons, shared-axis intersections and matched omissions."""
from collections import defaultdict
import numpy as np

import hf_inputs as hf
from hf_inputs import (p,pr,scan,ev,s,g,REF,DS,V,M,K,SIGNALS,require,TOL,EPS,
                       NUM,PAIRS,ARMS,OLD,IDS,BATCH,DEN)
import hf_omit

FILTERS=('raw','all12','spare','iso','omit27','adverse','all12_iso','spare_iso',
         'all12_omit','spare_omit','all12_iso_omit','spare_iso_omit')
DESCRIPTION=('micro_tp','fp','tp','micro_inclusive','fp_inclusive','micro_strict','fp_strict')
RANKS=('auc','ap','micro05','rounded_auc','rounded_ap','rounded_micro05')
OLD_INDEX=np.asarray([hf.se.KEYS.index(g.NAMES[a,b])for a,b in OLD])


def part(items,lo,hi,sig,axis,spot):
    # Remap only the selected columns within a block. The P23 scorer itself is untouched.
    selected,back=np.unique(np.r_[lo,hi],return_inverse=True)
    l,r=np.split(back,2)
    require(len(selected)<=len(scan.STATIC) and np.array_equal(selected[l],lo) and
        np.array_equal(selected[r],hi),'batch labels')
    inputs={}
    for cat,(a,b,y,c,t,_,i,j)in items.items():
        x=np.ascontiguousarray(c[:,selected])
        z=np.ascontiguousarray(t[:,selected])
        cuts=None
        if sig==0:
            v=np.where(a[:,sig,None]>=2.,x[:,r],x[:,l])
            idx=(95*len(a)+99)//100-1
            cuts=np.partition(v,idx,axis=0)[idx]
        inputs[cat]=a,b,y,x,z,cuts,i,j
    return scan.assemble(inputs,l,r,axis,sig,spot)


def exact(ref,ap,grid,lo,hi,sig,ctx):
    """Reconstruct the rational AP whenever a reported value is within 1e-12 of a comparator."""
    y,z,x,weights,numer,den=ctx
    ordered=np.sort(ref)
    near=np.searchsorted(ordered,ap)
    ext=np.r_[ordered,np.inf]
    mask=ev.masks(ref,'gt')(ap)
    small=np.minimum(abs(ext[near]-ap),abs(ext[near-1]-ap))<=EPS
    count=changed=0
    cache={}
    risk=z[:,sig]
    events=np.unique(risk)
    pos=np.searchsorted(events,grid)
    for j in np.flatnonzero(small.any(1)):
        slots=np.flatnonzero(small[j])
        for a in np.unique(pos[slots]):
            tag=(int(lo[j]) if a else None,int(hi[j]) if a<len(events) else None,int(a))
            use=slots[pos[slots]==a]
            if tag not in cache:
                score=np.where(risk>=grid[use[0]],x[:,hi[j]],x[:,lo[j]])
                n=ev.num(score,y,weights)
                cache[tag]=sum(1<<k for k,w in enumerate(numer) if n>w),n/den
            m,f=cache[tag]
            require(np.abs(ap[j,use]-f).max()<=EPS,'rational AP')
            changed+=sum((int(v)^m).bit_count()for v in mask[j,use])
            mask[j,use]=m
            count+=len(use)
    return mask,count,changed


def match(parts,counts,rank,masks,panel,arms,sig,start,prior):
    """Read every overlapping P23b row, including older control bits and all resolution choices."""
    end=min(start+len(panel),len(OLD))
    n=end-start
    if n<=0:
        return 0
    root,rec=prior[SIGNALS[sig]]
    by=defaultdict(list)
    for j,i in enumerate(OLD_INDEX[start:end]):
        key=hf.se.KEYS[i]
        require(g.NAMES[arms[j]]==key,'matched route')
        offset=int(i//scan.CHUNK*scan.CHUNK)
        by[offset].append((j,int(i-offset)))
    for a,idx in by.items():
        b=min(a+scan.CHUNK,len(hf.se.KEYS))
        new,old=np.array(idx).T
        with pr.block(root,rec,a,b) as v:
            for d in DS:
                if d!=K:
                    require(np.array_equal(counts[d][new][:,:,[0,1,5,6,3,4]],v[d+'_alarms'][old]),'P23b alarms')
                x=rank[d][new][:,:,[1,4]if d==K else [0,3]]
                require(np.allclose(x,v[d+'_rank'][old],atol=TOL,rtol=0),'P23b ranks')
                y=p.expand_runs(v[d+'_first'],v[d+'_values'],(b-a,len(parts[d])))
                require(np.array_equal(masks[d][new],y[old]),'P23b component bits')
            value=p.expand_runs(v['joint_first'],v['joint_values'],(b-a,panel.shape[1]))
            require(np.array_equal(panel[new],value[old]),'P23b panels')
    return n


def intersection(data,grids,raw,flag,lo,hi,sig,counts,rank,ref):
    z,_,ix=grids[SIGNALS[sig]]
    row,st=np.nonzero(raw==ev.FULL)
    fields={'line':row.astype(np.uint16),'state':st.astype(np.uint16)}
    merged=flag[row,st,2]==p.ALL
    spare=merged.copy()
    adverse=np.ones(len(row),bool)
    iso=adverse.copy()
    omit=adverse.copy()
    for d in (V,M):
        q=counts[d][row,ix[d][st]]
        v=rank[d][row,ix[d][st]]
        a=ref[d]['alarm']
        for j,(micro,fp) in enumerate(((0,1),(5,6),(3,4))):
            spare&=(q[:,micro]>a[j,0].max()+1)&(q[:,fp]<a[j,1].min())
        adverse&=(q[:,5]>a[:,0].max())&(q[:,4]<=a[:,1].min())
        iso&=v[:,2]>ref[d]['iso'].max()
        whole,held=hf_omit.evaluate(data[d],lo,hi,sig,z,row,st,ref[d]['omission'])
        require(np.array_equal(whole[:,:3],q[:,:3]) and np.allclose(whole[:,3:],v[:,:3],
                   atol=TOL,rtol=0) and np.isfinite(held).all(),'matched product audit')
        passed=pr.rs.ok(held)
        omit&=passed.all(1)
        fields[d+'_held']=held
        fields[d+'_retained']=passed.sum(1).astype(np.uint8)
    fields['diagnoses']=np.stack((np.ones(len(row),bool),merged,spare,iso,omit,adverse,merged&iso,
                 spare&iso,merged&omit,spare&omit,merged&iso&omit,spare&iso&omit),axis=1)
    require(fields['diagnoses'].shape==(len(row),len(FILTERS)),'condition mask')
    return fields


def compute(context,signal,start,stop,spot=False,check_old=True):
    data,scaled,meta,fixed,ref,grids,prior,ctx=context
    z,axes,ix=grids[signal]
    sig=SIGNALS.index(signal)
    lo,hi=[np.ascontiguousarray(v) for v in IDS[start:stop].T]
    counts,rank,masks,packed={},{},{},{}
    out={}
    checks=dict(states=(stop-start)*len(z))
    for d in DS:
        a,b=part(data[d],lo,hi,sig,axes[d],spot)
        u,v=part(scaled[d],lo,hi,sig,axes[d],spot)
        require(np.array_equal(a[:,:,[5,6,3,4]],u[:,:,[0,1,3,4]]) and
                np.array_equal(u[:,:,5:7],u[:,:,:2]),'rounded alarm consistency')
        c=np.concatenate([b,v],axis=2)
        for idx,target in ((0,hi),(-1,lo)):
            require(np.array_equal(a[:,idx,:],fixed[d][target,:7]) and
                np.allclose(c[:,idx,:],fixed[d][target,7:],atol=TOL,rtol=0),'static limit mismatch')
        if d==K:
            tagged=[]
            for j in range(2):
                result,n,h=exact(ref[K]['ap'][j],c[:,:,1+j*3],axes[K],lo,hi,sig,ctx[j])
                checks['ties'+str(j)]=n
                checks['flips'+str(j)]=h
                tagged.append(result)
            mask=np.stack(tagged,-1)
        else:
            mask=p.levels(ref[d],a,b,v)
        counts[d]=a
        rank[d]=c
        masks[d]=mask
        packed[d]=p.pack(mask,d)
        out[d+'_counts']=a
        out[d+'_rank']=c
        out[d+'_first'],out[d+'_values']=p.compressed_runs(mask)
    panel=p.joined(packed,ix).transpose(1,2,0)
    joint=(masks[K][:,ix[K],0]).copy()
    for d in (V,M):
        joint&=(masks[d][:,ix[d],0]&masks[d][:,ix[d],3])
    for j,(name,key)in enumerate(ev.GROUPS.items()):
        keep=(joint&key)==key
        require(np.array_equal(keep,(panel[:,:,j]&1)!=0),'shared identity')
        checks[name]=int(keep.sum())
    require(np.array_equal((panel&p.BOTH)==p.BOTH,panel==p.ALL),'factorization')
    checks['historical']=match(axes,counts,rank,masks,panel,PAIRS[start:stop],sig,start,prior)if check_old else 0
    out['joint_first'],out['joint_values']=p.compressed_runs(np.concatenate((panel,joint[:,:,None]),axis=-1))
    fields=intersection(data,grids,joint,panel,lo,hi,sig,counts,rank,ref)
    out.update(fields)
    checks.update(zip(FILTERS,fields['diagnoses'].sum(0).tolist(),strict=True))
    return out,checks
