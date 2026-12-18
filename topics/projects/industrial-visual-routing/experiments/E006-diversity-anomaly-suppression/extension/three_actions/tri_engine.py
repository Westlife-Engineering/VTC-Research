"""P29 exact three-way threshold sweep and the two-action counterfactuals."""
from collections import Counter
import numpy as np
import tri_data as td
from tri_data import (co,cc,cd,cp,hf,DS,V,M,K,pr,ev,p,prev,s,scan,ORIGINAL,TOL,
                      COUNT,TRIPLES,CHOICES,IDS,require)

GATES=('over_U','over_B','over_W2')
EXTRA=('drop_fp','drop_both','full_U','full_B','full_W2','full_U_W2','full_all',
       'drop_U_W2','drop_all','inside','inside_drop','inside_U_W2','inside_all',
       'inside_drop_U_W2','inside_drop_all')
PANEL=(*ORIGINAL,*GATES,*EXTRA)
DROPS=('micro','fp','auc')
TITLES=(*co.DESCRIPTION,*co.RANKS)
FULL=ORIGINAL.index('spare_iso_omit')
RAW=ORIGINAL.index('raw')


def test_change(counts,rank,d,own,w2):
    n=len(own)//2
    def compare(arr,op):
        values=arr[own]
        atU=np.tile(values[:n,:1],(2,1))
        atB=np.tile(values[:n,-1:],(2,1))
        return np.stack((op(values,atU),op(values,atB),op(values,arr[w2])),axis=2)
    if d==K:
        return compare(rank[:,:,1],lambda a,b:a>b+TOL)
    return compare(counts[:,:,0],np.greater)&compare(counts[:,:,1],np.less_equal)&compare(
          rank[:,:,0],lambda a,b:a>=b-TOL)


def assert_endpoints(ct,r,a,b,d,static):
    n=b-a
    rev=np.r_[n:2*n,0:n]
    require(np.array_equal(ct[:,0],ct[rev,-1]) and
            np.allclose(r[:,0],r[rev,-1],atol=TOL,rtol=0),'equal gate limits')
    # B=L gives the static L answer when the U branch is empty.
    low,upper,other=IDS[a:b].T
    z=np.flatnonzero(other==low)
    x=static[d][low[z]]
    require(np.array_equal(ct[z,-1],x[:,:7]) and
            np.allclose(r[z,-1],x[:,7:],atol=TOL,rtol=0),'static reference')
    # B=U is constant for both orientations including all CP ties.
    z=np.flatnonzero(other==upper)
    z=np.r_[z,z+n]
    if len(z):
        require((ct[z]==ct[z,:1]).all()and np.allclose(r[z],r[z,:1],atol=TOL,rtol=0),'constant H')


def ranks(d,items,lo,hi,own,w2,axis,static,refs,exact,first,stop,spot):
    a,v=co.part(items,lo,hi,1,axis,spot)
    merged=hf.rounded(items)
    b,z=co.part(merged,lo,hi,1,axis,spot)
    require(np.array_equal(a[:,:,[5,6,3,4]],b[:,:,[0,1,3,4]])and
            np.array_equal(b[:,:,5:7],b[:,:,:2]),'same rounded alert')
    rank=np.concatenate((v,z),axis=2)
    added=test_change(a,rank,d,own,w2)
    count=a[own]
    scores=rank[own]
    assert_endpoints(count,scores,first,stop,d,static)
    checks=Counter()
    if d==K:
        controls=[]
        for j,left in enumerate((items,merged)):
            y,_,_,weights,nums,den=exact[j]
            _,risk,labels,_,responses,_,_,order=next(iter(left.values()))
            require(np.array_equal(y,labels>0)and np.array_equal(order,np.arange(len(y))),'KSDD2 order')
            bm,near,changed=co.exact(refs[d]['ap'][j],scores[:,:,1+3*j],axis,lo[own],
                         hi[own],1,(y,risk,responses,weights,nums,den))
            controls.append(bm)
            checks['ties'+str(j)]=near
            checks['flips'+str(j)]=changed
        status=np.stack(controls,-1)
    else:
        status=p.levels(refs[d],count,v[own],z[own])
    return count,scores,status,added,checks


def summarize(f,size,rows,inside):
    n=2*rows
    # P27's first 19 panels, then direct comparisons, then intersections.
    prior=cc.reduction.compact(f,n,size)
    g=prev.segments(f['change_values'],f['change_first'],size)
    g[:,1]+=len(ORIGINAL)
    idx,st=f['line'].astype(np.int32),f['state'].astype(np.int32)
    t=np.searchsorted(f['change_first'],idx*size+st,side='right')-1
    u,b,w=f['change_values'][t].T
    full=f['diagnoses'][:,-1]
    u,b,w=(q&full for q in (u,b,w))
    e=u&w
    s=e&b
    drop_fp=full.copy()
    drop_both=full.copy()
    for d in (V,M):
        v=f.pop(d+'_held')
        fail=cc.omission_ids(v)
        f[d+'_failure']=fail
        weakest=v.min(1)if len(v)else np.empty((0,3))
        require(np.array_equal(ev.pop(fail.astype(np.uint32)),v.shape[1]-f[d+'_retained']),
                'leave-one masks')
        # Margins are only needed for complete points; keep each worst metric.
        f[d+'_min']=weakest[full]
        drop_fp&=weakest[:,1]>=1
        drop_both&=(weakest[:,0]>=2)&(weakest[:,1]>=1)
    center=inside[idx//rows,st]
    flags=np.stack((drop_fp,drop_both,u,b,w,e,s,e&drop_both,s&drop_both,
           center&full,center&drop_both,center&e,center&s,center&e&drop_both,center&s&drop_both),1)
    require(flags.shape==(len(idx),len(EXTRA))and np.all(drop_both<=drop_fp),'strict panels')
    f['strict']=np.packbits(flags,axis=1,bitorder='little').view('<u2').ravel()
    h=cc.reduction.spans(idx,st,flags)
    h[:,1]+=len(ORIGINAL)+len(GATES)-2
    cuts=np.concatenate((prior['segments'],g,h))
    actual=np.zeros((n,len(PANEL)),np.int32)
    runs=np.zeros_like(actual)
    np.add.at(actual,(cuts[:,0],cuts[:,1]),cuts[:,3]-cuts[:,2]+1)
    np.add.at(runs,(cuts[:,0],cuts[:,1]),1)
    require(np.array_equal(actual[:,:len(ORIGINAL)],prior['counts'])and
      np.array_equal(actual[:,-len(EXTRA):].sum(0),flags.sum(0)) and
      np.all(actual<=size)and np.all(runs<=actual),'joint accounting')
    f['counts']=actual
    f['runs']=runs
    f['spans']=cuts
    f['control']=prior['control']
    f['failed']=prior['failed_omit']
    f['histogram']=prior['histogram']


def block(view,grid,ref,static,exact,a,b,inside,spot=False):
    pairs,lo,hi,own,w2=td.layout(a,b)
    z,axes,ix,coords=grid
    items=td.transform(view,coords,pairs)
    count,rank,level,pack={},{},{},{}
    f={}
    ctr=Counter(states=len(own)*len(z))
    changes=np.ones((len(own),len(z),3),bool)
    for d in DS:
        val,score,bits,extra,checks=ranks(d,items[d],lo,hi,own,w2,axes[d],static,ref,exact,a,b,spot)
        count[d]=val
        rank[d]=score
        level[d]=bits
        pack[d]=p.pack(bits,d)
        changes&=extra[:,ix[d]]
        ctr.update(checks)
        f[d+'_counts']=val
        f[d+'_rank']=score
        f[d+'_first'],f[d+'_values']=p.compressed_runs(bits)
    panel=p.joined(pack,ix).transpose(1,2,0)
    joint=level[K][:,ix[K],0].copy()
    for d in (V,M):
        joint&=level[d][:,ix[d],0]&level[d][:,ix[d],3]
    for j,mask in enumerate(ev.GROUPS.values()):
        require(np.array_equal((joint&mask)==mask,(panel[:,:,j]&1)>0),'comparison order')
    require(np.array_equal((panel&p.BOTH)==p.BOTH,panel==p.ALL),'reading identity')
    f['joint_first'],f['joint_values']=p.compressed_runs(np.concatenate((panel,joint[:,:,None]),-1))
    f['change_first'],f['change_values']=p.compressed_runs(changes)
    pos=1
    data=co.intersection(items,{co.SIGNALS[pos]:(z,axes,ix)},joint,panel,lo[own],hi[own],
                          pos,count,rank,ref)
    f.update(data)
    summarize(f,len(z),b-a,inside)
    n=b-a
    for j,(_,u,t)in enumerate(TRIPLES[a:b]):
        if t==TRIPLES[a+j][0]:
            require((~changes[[j,n+j],:,2]).all(),'W2 boundary')
        if t==u:
            require((~changes[[j,n+j],:,:2]).all()and
                    (f['counts'][[j,n+j],:len(ORIGINAL)]%len(z)==0).all(),'G boundary')
    ctr.update(dict(zip(PANEL,f['counts'].sum(0).tolist(),strict=True)))
    return f,dict(ctr)
