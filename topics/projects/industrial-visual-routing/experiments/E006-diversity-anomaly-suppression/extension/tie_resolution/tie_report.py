"""P21b raw tie evidence, all policies and orientation checks."""
from pathlib import Path
import argparse
import numpy as np
import tie_run as t
from tie_run import s,cr,ov,F,I,P,e,DS,NAME,SHIFT,require,load,hashfile,run_dir

OUT=t.HERE/'results'
FIG=OUT/'figures'
REV=ov.REV
TOL=1.e-14


def inputs():
    root=run_dir(NAME)
    rec=load(root/'accepted.json')
    require(rec['stamp']==t.check() and rec['config']==hashfile(root/'config.json')
        and all(hashfile(root/k)==v for k,v in rec['files'].items()),'P21b receipts')
    return root,np.load(root/'delta.npy'),np.load(root/'y.npy'),np.load(root/'t.npy')


def pieces(root):
    for i,j in t.PIECES:
        path=root/f'batches/{i:05d}'
        rec=load(path/'accepted.json')
        require(rec['arms']==list(F[i:j]) and all(hashfile(path/k)==v for k,v in rec['files'].items()),
                'P21b source changed')
        x=[np.load(path/(k+'.npy'),allow_pickle=False,mmap_mode='r') for k in
            ('head','moves','positive','groups','tie_key')]
        yield i,j,*x


def calc(a):
    w=a[...,1,:]
    b=a[...,0,:]
    x=a[...,2,:]
    r=w[...,3]-b[...,0]
    total=w[...,0]-b[...,0]
    normal=(b[...,3]-b[...,0]-w[...,3]+w[...,0])*.5
    resolved=(b[...,-3:]-w[...,-3:])*.5
    merged=(b[...,5]-b[...,4]-w[...,5]+w[...,4])*.5
    return dict(W_minus_L=total,B_minus_L=b[...,3]-b[...,0],R_minus_L=r,AP_shift=x[...,3]-x[...,0],
        normal=normal,other=total-normal,equal=resolved[...,0],near=resolved[...,1],far=resolved[...,2],
        high_first_L=b[...,1]-b[...,0],high_last_L=b[...,2]-b[...,0],
        high_first_W=w[...,1]-w[...,0],high_last_W=w[...,2]-w[...,0],
        R_tie_only=w[...,6]-b[...,0],B_tie_only=b[...,6]-b[...,0],
        R_equal=w[...,9],R_near=w[...,10],R_far=w[...,11],
        rounded_W_minus_L=w[...,4]-b[...,4],rounded_normal=merged,
        rounded_R_minus_L=w[...,5]-b[...,4],rounded_B_minus_L=b[...,5]-b[...,4])


def grouping(z):
    g=ov.groups()
    for k,ids in g.items():
        for name,m in (('all',np.ones(len(ids),bool)),('positive',z[ids]>0),('negative',z[ids]<0),
             ('zero',z[ids]==0),('small_positive',(z[ids]>0)&(z[ids]<=1e-6)),
             ('small_negative',(z[ids]<0)&(z[ids]>=-1e-6))):
            if m.any():
                yield k,name,ids[m]


def collection(v,z,verify):
    signs=calc(v)
    near=np.abs(v[:,:,6]-v[:,:,3])<TOL
    require(np.allclose(signs['normal'],sum(signs[k]for k in e.PARTS),rtol=0,atol=TOL),'components')
    reduced=[]
    for group,side,where in grouping(z):
        stats=dict(group=group,side=side,n=len(where),mean=z[where].mean(),
          min_abs=np.abs(z[where]).min(),max_abs=np.abs(z[where]).max(),
          tie_only_B=int(near[where,0].sum()),tie_only_R=int(near[where,1].sum()),
          tie_only_A=int(near[where,2].sum()))
        for k,x in signs.items():
            stats[k]=x[where].mean()
        reduced.append(stats)
    s.checked_csv(OUT/'groups.csv',reduced,verify)
    book=[]
    for i,k in enumerate(F):
        stats=dict(**P[k],delta=z[i],reverse=s.reverse(k),tie_only_B=int(near[i,0]),
            tie_only_R=int(near[i,1]),tie_only_A=int(near[i,2]))
        stats.update({l:x[i] for l,x in signs.items()})
        book.append(stats)
    for i in range(0,len(book),3000):
        s.checked_csv(OUT/f'decomposition_{i//3000}.csv',book[i:i+3000],verify)
    good=(z>0)&(REV>=0)
    pair=[]
    for group,ix in ov.groups().items():
        if group.startswith('P4.boundary.'):
            continue
        for k,h in (('all_nonzero',good),('under_1e-6',good&(z<=1.e-6)),('above_1e-6',good&(z>1.e-6)),
                    ('zero',(z==0)&(REV>np.arange(len(F))))):
            i=ix[h[ix]]
            if not len(i):
                continue
            r=REV[i]
            require((REV[r]==i).all() and set(r)<=set(ix) and (z[i]+z[r]==0).all(),'symmetry')
            row=dict(group=group,subset=k,n=len(i))
            for name,data in signs.items():
                both=(data[i]+data[r])/2
                row[name]=both.mean()
                row[name+'_positive']=int((both>TOL).sum())
                row[name+'_negative']=int((both < -TOL).sum())
            pair.append(row)
    s.checked_csv(OUT/'pairs.csv',pair,verify)
    def top(group,side):
        return next(r for r in reduced if r['group']==group and r['side']==side)
    small=top('P4.grid','small_positive')
    require(small['n']==92 and abs(small['B_minus_L']-.03637668526778594)<TOL,'P21 mismatch')
    peaks=list(dict.fromkeys([*ov.PAIRED,'SC1751',
            *(F[i]for i in np.argsort(-np.abs(signs['normal']))[:2]),
            *(F[i]for i in np.argsort(-np.abs(signs['near']))[:2]),
            *(F[i]for i in np.argsort(-np.abs(signs['far']))[:2]),
            *(F[i]for i in np.argsort(-np.abs(signs['B_minus_L'])) if i<8010 and
                       0<abs(z[i])<=1.e-6 and not near[i,0])]))
    focus=[]
    for k in peaks:
        i=I[k]
        for j,name in enumerate(SHIFT):
            focus.append(dict(arm=k,low=P[k]['low'],high=P[k]['high'],delta=z[i],
                         comparison=name,**dict(zip(e.HEAD,v[i,j],strict=True))))
    s.checked_csv(OUT/'focus.csv',focus,verify)
    return signs


def top_blocks(g,arm,part,shift):
    raw=g[:,5]
    forward=g[:,6]-raw
    reverse=g[:,7]-raw
    observed=forward if shift>0 else reverse if shift<0 else np.zeros(len(g))
    idx=np.argmax(np.abs(observed))
    row=dict(arm=arm,comparison=part,shift=shift,n=len(g),top=int(idx),change=observed[idx],
             block_mass=raw[idx],top_score=g[idx,0],block_start=int(g[:idx,1:5].sum()),
             top10=observed[:10].sum(),both_sides=int(((g[:,1:3].sum(1)>0)&(g[:,3:5].sum(1)>0)).sum()))
    row.update({k:int(x) for k,x in zip(e.PACK[1:5],g[idx,1:5],strict=True)})
    return row


def ordinal(y,a,h):
    """Rank twice using dense lexicographic group indices, retaining all within-side ties."""
    import sklearn.metrics as sm
    result=[]
    _,rank=np.unique(a,return_inverse=True)
    for priority in (rank,2*rank+h,2*rank-h):
        result.append(sm.average_precision_score(y,priority))
    return np.array(result)


def all_rows(verify):
    s.install()
    root,z,y,h=inputs()
    tag=load(s.LOCK)['design']['prior']
    q,scores,w,gate,_=s.hosts('test',DS,tag)
    require(np.array_equal(y,[r['gold'] for r in q]) and np.array_equal(h.T,gate[:,s.GATE]),
            'signed inputs')
    at=np.flatnonzero(y)
    heads=[]
    samples=[]
    checks=[]
    patient=[]
    blocks=[]
    start=0
    for i,j,head,moves,spec,g,key in pieces(root):
        heads.append(head)
        require(np.allclose(spec.sum(2),head[:,:,[0,3,9,10,11]],rtol=0,atol=TOL),'positive sums')
        for t0 in range(i,j):
            k=F[t0]
            sample=spec[t0-i]
            z0=z[t0]
            v=head[t0-i]
            if t0 in (i,j-1) or k in ov.PAIRED or (t0<8010 and abs(z0)<=1.e-6):
                for j0,(xx,dd) in enumerate(((scores[:,s.NAMES['low'][t0]],z0),
                                         (w[:,t0],-z0),(scores[:,s.STATIC.index('AP192')],z0))):
                    from sklearn.metrics import average_precision_score
                    sc=np.r_[ordinal(y,xx,h[t0]),average_precision_score(y,xx+h[t0]*dd),
                        average_precision_score(y,np.rint(xx*8)),
                        average_precision_score(y,np.rint((xx+h[t0]*dd)*8))]
                    err=float(np.abs(sc-v[j0,:6]).max())
                    require(err<TOL,'independent average precision')
                    checks.append(dict(arm=k,comparison=SHIFT[j0],max_error=err))
            for j0,part in enumerate(SHIFT):
                m=3*(t0-i)+j0
                a=g[key[m]:key[m+1]]
                require(np.allclose(a[:,5:].sum(0),v[j0,:3],rtol=0,atol=TOL),'group sums')
                row=top_blocks(a,k,part,z0 if j0!=1 else -z0)
                for c,name in enumerate(e.PARTS):
                    for u,label in enumerate(e.MOVES):
                        row[name+'_'+label]=int(moves[t0-i,j0,:,c,u].sum())
                blocks.append(row)
            if k in ov.PAIRED or (t0<8010 and 0<abs(z0)<=1.e-6):
                summed=(sample[0,:,2:]-sample[1,:,2:])/2
                order=np.max(np.abs(summed),axis=1)
                p=int(order.argmax())
                samples.append(dict(arm=k,delta=z0,max_abs=order[p],query=int(at[p]),high=int(h[t0,at[p]]),
                        **dict(zip(e.PARTS,summed[p],strict=True))))
                patient.append((k,order))
        if len(blocks)>=9000 or j==len(F):
            s.checked_csv(OUT/f'blocks_{start}.csv',blocks,verify)
            start+=1
            blocks=[]
    s.checked_csv(OUT/'samples.csv',samples,verify)
    s.checked_csv(OUT/'independent.csv',checks,verify)
    pop=np.vstack([b for k,b in patient if 0<z[I[k]]<=1e-6 and I[k]<8010])
    require(len(pop)==92,'tiny cohort')
    s.checked_csv(OUT/'positives.csv',[dict(query=int(index),group=q[index]['group_id'],
        high=int(h[0,index]),mean_max_abs=float(pop[:,j].mean()),max_abs=float(pop[:,j].max()),
        most=int((pop.argmax(1)==j).sum()))for j,index in enumerate(at)],verify)
    collection(np.concatenate(heads),z,verify)
    print('rows',len(F),'sklearn',len(checks),'max',max(r['max_error'] for r in checks),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    all_rows(ap.parse_args().verify)
