"""Reduce each signal on its actual axis. Record unsuccessful directions and every winning span."""
from argparse import ArgumentParser
from collections import Counter
import multiprocessing as mp
import time
import numpy as np
import rp_compute as c
import rp_overlap as overlap
from rp_data import (TAG,ROOT,OUT,HERE,DS,V,M,K,co,prev,install,s,ev,p,pr,RISKS,DIRECTIONS,CHUNKS,
                     REF,checked_csv,csv_rows,require,load,run_dir,hashfile,digest)
PANEL=(*prev.PANEL,'host21')
BUNDLE=ROOT/'panels'
MAIN='spare_iso_omit'
ONE_HOST=ev.FULL^sum(1<<REF.index(k)for k in ('DINO192','PC_MAP_1','PC_MAP_5'))
STAGES=('AP192','previous','raw','all12','spare','iso','omit27','all12_omit',
        'all12_iso_omit',MAIN,'host21')


def spans(line,state,tests):
    if not len(state):
        return np.empty((0,4),np.int32)
    dx=np.diff(line)
    dy=np.diff(state)
    require(np.all((dx>0)|((dx==0)&(dy>0))),'state sorting')
    gap=(dx>0)|(dy!=1)
    begin=tests.copy()
    end=tests.copy()
    begin[1:]&=(gap[:,None]|~tests[:-1])
    end[:-1]&=(gap[:,None]|~tests[1:])
    j,a=np.where(begin.T)
    h,b=np.where(end.T)
    require(np.array_equal(j,h)and np.array_equal(line[a],line[b])and
            np.array_equal(b-a,state[b]-state[a]),'complete success runs')
    return np.column_stack((line[a],j+2,state[a],state[b])).astype(np.int32)


def compact(f,n,size):
    start=f['joint_first'].astype(np.int64)
    data=f['joint_values']
    length=np.diff(start,append=n*size)
    loc=np.flatnonzero(start%size==0)
    require(np.all(length>0)and np.array_equal(start[loc],np.arange(n)*size),'encoded order')
    raw=data[:,3]
    total=ev.pop(raw)
    hit=np.stack([(raw&x)==x for x in ev.GROUPS.values()],1)
    host=(raw&ONE_HOST)==ONE_HOST
    require(np.array_equal((data[:,:3]&1)>0,hit)and (host|~hit[:,2]).all(),'original tests')
    control=np.add.reduceat(((raw[:,None]&ev.BITS)>0)*length[:,None],loc,axis=0).astype(np.int32)
    hist=np.bincount((start//size)*25+total,weights=length,minlength=n*25).reshape(n,25).astype(np.int32)
    require(np.all(hist.sum(1)==size)and np.array_equal(control.sum(1),hist@np.arange(25)),'opponents')
    line=f['line'].astype(np.int32)
    state=f['state'].astype(np.int32)
    at=np.searchsorted(start,line*size+state,side='right')-1
    require(np.array_equal(np.bincount(line,minlength=n),hist[:,24])and
            np.all(data[at,3]==ev.FULL),'every raw success')
    rules=ev.pop(data[at,2])
    tests=f['diagnoses']
    held=[]
    for d in (V,M):
        v=f[d+'_held']
        mask=pr.rs.ok(v)
        require(np.array_equal(mask.sum(1),f[d+'_retained']),'omission denominator')
        held.append(mask)
    held=np.column_stack(held)
    retained=held.sum(1)
    require(tests[:,0].all() and np.array_equal(tests[:,1],rules==12)and
            np.array_equal(tests[:,4],retained==27),'intersections')
    nearly=retained>=26
    tests=np.column_stack((tests,nearly,tests[:,1]&nearly,tests[:,2]&nearly,tests[:,7]&nearly))
    rle=prev.segments(np.column_stack((hit[:,:2],host)),start,size)
    rle[rle[:,1]==2,1]=len(PANEL)-1
    cuts=np.vstack((rle,spans(line,state,tests)))
    counts=np.zeros((n,len(PANEL)),np.int32)
    runs=np.zeros_like(counts)
    np.add.at(counts,(cuts[:,0],cuts[:,1]),cuts[:,3]-cuts[:,2]+1)
    np.add.at(runs,(cuts[:,0],cuts[:,1]),1)
    require(np.array_equal(counts[:,[0,1,2,-1]],np.add.reduceat(
         np.column_stack((hit,host))*length[:,None],loc,axis=0))and
         np.array_equal(counts[:,2:-1].sum(0),tests.sum(0)),'event totals')
    prod=np.zeros((n,27),np.int32)
    np.add.at(prod,line,~held)
    rr=np.zeros((n,13),np.int32)
    np.add.at(rr,(line,rules),1)
    om=np.zeros((n,28),np.int32)
    np.add.at(om,(line,retained),1)
    return dict(counts=counts,runs=runs,control=control,histogram=hist,segments=cuts,
           failed_omit=prod,rules=rr,retained=om)


def validate(z,cuts,counts):
    cuts=cuts[np.lexsort((cuts[:,2],cuts[:,1],cuts[:,0]))]
    i,j,a,b=cuts.T
    require(np.all((a>=0)&(b<len(z))&(b>=a))and np.all((i[1:]!=i[:-1])|(j[1:]!=j[:-1])|
        (b[:-1]+1<a[1:])),'disjoint maximal runs')
    require(np.all((j<2)|(j==len(PANEL)-1)|((a>0)&(b<len(z)-1))),'24 fixed endpoints')
    lo=np.r_[-np.inf,z][a]
    hi=z[b]
    require(np.all(hi>lo),'axis edges')
    width=np.zeros_like(counts,dtype=np.float64)
    length=np.zeros_like(counts)
    np.maximum.at(width,(i,j),hi-lo)
    np.maximum.at(length,(i,j),b-a+1)
    return cuts,width,length


def reduce_one(args):
    name,stamp,key,verify=args
    root,h,z,axes=overlap.header(name,stamp)
    require(hashfile(root/'accepted.json')==key and np.array_equal(z,np.unique(np.concatenate(
                 list(axes.values()))))and np.isposinf(z[-1]),'bound axis')
    store=[]
    for a,b in CHUNKS:
        rec,f=overlap.piece(root,h,a,b)
        with f:
            part=compact(f,b-a,len(z))
        require(all(part['counts'][:,j].sum()==rec['stats'][k]for j,k in enumerate(PANEL[:-1])),
                'reduced piece')
        part['segments'][:,0]+=a
        store.append(part)
    arrays={k:np.concatenate([v[k]for v in store])for k in store[0]}
    arrays['segments'],arrays['width'],arrays['longest']=validate(z,arrays['segments'],arrays['counts'])
    arrays['axis']=z
    fp=p.compress(BUNDLE/(name+'.npz'),arrays,verify)
    return name,fp,len(arrays['segments']),int(arrays['runs'][:,PANEL.index(MAIN)].sum())


def inventory(stamp):
    root=run_dir(TAG)
    g=load(root/'accepted.json')
    meta=load(root/'inputs.json')
    require(g['stamp']==stamp==meta['stamp']and g['inputs']==hashfile(root/'inputs.json')and
            meta['config']==hashfile(root/'config.json')and g['run']==root.name==meta['run']and
            set(g['signals'])==set(RISKS),'original inventory')
    for k,val in meta['tables'].items():
        require(hashfile(OUT/(k+'.csv'))==val['sha256'],'input index')
    return g


def formula(stamp):
    return dict(stamp=stamp,source=hashfile(__file__),overlap=hashfile(HERE/'rp_overlap.py'),
        design=hashfile(run_dir(TAG)/'accepted.json'),panel=list(PANEL),controls=list(REF),
        directions=list(DIRECTIONS),signals=list(RISKS))


def reduce_all(stamp,workers,verify):
    receipt=inventory(stamp)
    plan=formula(stamp)
    tasks=[(n,stamp,receipt['signals'][n],verify)for n in RISKS]
    start=time.time()
    keys={}
    segments=complete=0
    with mp.get_context('fork').Pool(workers)as pool:
        for i,(name,fp,b,a)in enumerate(pool.imap_unordered(reduce_one,tasks),1):
            keys[name]=fp
            segments+=b
            complete+=a
            if i==1 or i%50==0 or i==len(tasks):
                print(i,segments,complete,time.time()-start,flush=True)
    require(plan==formula(c.check())and set(keys)==set(RISKS),'reduction scope')
    s.rs.fixed(BUNDLE/'accepted.json',dict(spec=plan,files=keys,segments=segments,complete=complete),verify)


def read(name,meta):
    f=BUNDLE/(name+'.npz')
    require(hashfile(f)==meta['files'][name],'signal summaries')
    with np.load(f,allow_pickle=False)as inp:
        return {k:inp[k]for k in inp.files}


def midpoint(lo,hi):
    require(np.isfinite(lo) and np.isfinite(hi) and lo<hi,'interior')
    t=(lo+hi)/2.
    return (float(t),0)if lo<t<=hi else(float(hi),1)


def record(name,routes,z,segment):
    i,j,a,b=map(int,segment)
    lo,hi=z[a-1],z[b]
    value,fallback=midpoint(lo,hi)
    state=int(np.searchsorted(z,value))
    require(a<=state<=b,'midpoint index')
    r=routes[i]
    return dict(signal=name,index=r['index'],arm=r['arm'],low=r['low'],high=r['high'],
             direction=r['origin'],row=i,rule=PANEL[j],first=a,last=b,states=b-a+1,left=lo,right=hi,
             width=hi-lo,midpoint=value,used_right=fallback,state=state)


def complete_table(stamp,verify):
    receipt=inventory(stamp)
    meta=load(BUNDLE/'accepted.json')
    require(meta['spec']==formula(stamp),'panel signature')
    routes=csv_rows(OUT/'directions.csv')
    out=[]
    for name in RISKS:
        f=read(name,meta)
        z=f['axis']
        cuts=f['segments']
        focus=cuts[cuts[:,1]==PANEL.index(MAIN)]
        out.extend(record(name,routes,z,v)for v in focus)
    require(len(out)==meta['complete'] and sum(r['states']for r in out)==receipt['stats'][MAIN],
            'complete intersection')
    print('complete',checked_csv(OUT/'segments'/'complete.csv',out,verify),flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('smoke','reduce','complete'))
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=10)
    a=ap.parse_args()
    install()
    stamp=c.check()
    if a.action=='smoke':
        for name in ('MS0060','MS0296','MS0556','MS0194','MS0739','MS1339'):
            file=run_dir(TAG)/'signals'/name/'accepted.json'
            print(reduce_one((name,stamp,hashfile(file),False)),flush=True)
    elif a.action=='reduce':
        reduce_all(stamp,a.workers,a.verify)
    else:
        complete_table(stamp,a.verify)
