"""Variable-length projection of the P26 native sweeps, precision and omission checks."""
import numpy as np
import rp_data as rd
from rp_data import (hf,co,prev,require,DS,V,M,K,TOL,p,ev,REF,ARMS,CHUNKS,BATCH,
                     RISKS,PREVIOUS,DIRECTIONS)


def block(view,start,stop,spot=True):
    (shared,native,ix),slot,raw,scaled,fixed,ref,exact=view
    lo,hi=[np.ascontiguousarray(v) for v in ARMS[start:stop].T]
    counts,rank,masks,packed={},{},{},{}
    out={}
    audit=dict(states=(stop-start)*len(shared))
    for d in DS:
        a,b=co.part(raw[d],lo,hi,slot,native[d],spot)
        u,v=co.part(scaled[d],lo,hi,slot,native[d],spot)
        require(np.array_equal(a[:,:,[5,6,3,4]],u[:,:,[0,1,3,4]]) and
                np.array_equal(u[:,:,5:7],u[:,:,:2]),'rounded alarm consistency')
        c=np.concatenate([b,v],axis=2)
        for i,target in ((0,hi),(-1,lo)):
            require(np.array_equal(a[:,i,:],fixed[d][target,:7]) and
                np.allclose(c[:,i,:],fixed[d][target,7:],atol=TOL,rtol=0),'static limit mismatch')
        if d==K:
            tagged=[]
            for j in range(2):
                result,n,h=co.exact(ref[K]['ap'][j],c[:,:,1+j*3],native[K],lo,hi,slot,exact[j])
                audit['ties'+str(j)]=n
                audit['flips'+str(j)]=h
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
    joint=masks[K][:,ix[K],0].copy()
    for d in (V,M):
        joint&=(masks[d][:,ix[d],0]&masks[d][:,ix[d],3])
    for j,(name,key) in enumerate(ev.GROUPS.items()):
        valid=(joint&key)==key
        require(np.array_equal(valid,(panel[:,:,j]&1)!=0),'shared identity')
        audit[name]=int(valid.sum())
    require(np.array_equal((panel&p.BOTH)==p.BOTH,panel==p.ALL),'resolution factors')
    out['joint_first'],out['joint_values']=p.compressed_runs(np.concatenate((panel,joint[:,:,None]),axis=-1))
    # The historical intersection API addresses the provided axes by its local slot.
    local={hf.SIGNALS[slot]:(shared,native,ix)}
    out.update(co.intersection(raw,local,joint,panel,lo,hi,slot,counts,rank,ref))
    audit.update(zip(co.FILTERS,out['diagnoses'].sum(0).tolist(),strict=True))
    retained=out[V+'_retained']+out[M+'_retained']
    for j,category in enumerate(('retain26','all12_26','spare_26','spare_iso_26')):
        audit[category]=int(((retained>=26)&out['diagnoses'][:,(0,1,2,7)[j]]).sum())
    require(audit['expanded']==audit['raw'] and audit['states']==joint.size,'counts')
    return out,audit


def prior_comparison(now,then,fresh,old,joint,axes):
    """One-to-one comparisons in the two block layouts, including every stored rank."""
    for d in DS:
        for key in (d+'_counts',d+'_rank'):
            a,b=now[key][fresh],then[key][old]
            if key.endswith('_rank'):
                require(np.allclose(a,b,rtol=0,atol=TOL),'P26 rank change '+key)
            else:
                require(np.array_equal(a,b),'P26 alarm change '+key)
    for d,size in [('joint',len(joint))]+[(d,len(axes[d])) for d in DS]:
        def take(f,ix):
            start,val=f[d+'_first'],f[d+'_values']
            row=start//size
            return [(start[row==i]%size,val[row==i])for i in ix]
        for a,b in zip(take(now,fresh),take(then,old),strict=True):
            require(np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1]),'P26 masks '+d)
    def passed(f,ix):
        row=f['line']
        return np.concatenate([np.flatnonzero(row==i)for i in ix])
    ia,ib=passed(now,fresh),passed(then,old)
    require(np.array_equal(np.bincount(now['line'],minlength=max(fresh)+1)[fresh],
                           np.bincount(then['line'],minlength=max(old)+1)[old]),'raw hits')
    for k in ('state','diagnoses',V+'_retained',M+'_retained',V+'_held',M+'_held'):
        require(np.array_equal(now[k][ia],then[k][ib]),'P26 raw winner '+k)
    return len(ia)
