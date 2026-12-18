"""Join P23 native axes by right-closed events. Every bit is one P22 opponent."""
import argparse
import math
import multiprocessing as mp
import time
from itertools import chain
from pathlib import Path

import numpy as np
import limit_scan as scan
from limit_scan import (DIR,KEYS,SIGNALS,DS,ROOT,P22,OUT,inp,g,p4,s,csv_rows,checked_csv,
                        install,hashfile,digest,require,load,run_dir)

REF=s.REF
V,M,K=DS
FULL=(1<<len(REF))-1
GROUPS={'AP192':1<<REF.index('AP192'),'previous':4095,'expanded':FULL}
BITS=np.array([1<<i for i in range(24)],np.uint32)
COUNT=np.array([i.bit_count() for i in range(256)],np.uint8)
TOL=1.e-14
EPS=1.e-12
BASE=ROOT/'screen'
SAVE=OUT/'grid'
SHARED=None


def write(name,rows,verify):
    dest=SAVE/(name+'.csv')
    if not verify:
        dest.parent.mkdir(exist_ok=True,parents=True)
    info=checked_csv(dest,rows,verify)
    require(info['bytes']<5_000_000,'split CSV '+str(dest))
    return info


def masks(arr,kind):
    """Lookup for x > cut, x >= cut or x <= cut."""
    order=np.argsort(arr,kind='stable')
    prefix=np.r_[np.uint32(0),np.bitwise_or.accumulate(BITS[order])]
    if kind=='le':
        prefix=prefix^FULL
    def compute(x):
        return prefix[np.searchsorted(arr[order],x,side='right' if kind=='ge' else 'left')]
    return compute


def bits(text):
    return sum((1<<j) for j,c in enumerate(text) if c=='1')


def string(x):
    return f'{int(x):024b}'[::-1]


def pop(x):
    return COUNT[x&255]+COUNT[(x>>8)&255]+COUNT[x>>16]


def num(score,y,scale):
    p=np.sort(score[y])
    n=np.sort(score[~y])
    tp=len(p)-np.searchsorted(p,p,side='left')
    den=tp+len(n)-np.searchsorted(n,p,side='left')
    return sum(int(t)*scale[d] for t,d in zip(tp,den,strict=True))


def table(d,stem,keys):
    keep=set(keys)
    data=[r for f in sorted((P22/d).glob(stem+'_*.csv')) for r in csv_rows(f) if r['arm'] in keep]
    require(len(data)==len(keep)==len({r['arm'] for r in data}),'prior size')
    return {r['arm']:r for r in data}


def controls(d):
    names=(*scan.P4KEYS,*scan.STATIC)
    q=table(d,'quality',set(names)|set(REF))
    a=table(d,'check',REF)
    ref=np.array([int(q[k]['index']) for k in REF])
    folder=run_dir('pressure-grid-'+d)
    require(load(folder/'accepted.json')['files']['alarms']==hashfile(folder/'alarms.npy'),'pressure count')
    data=np.load(folder/'alarms.npy',allow_pickle=False).sum(axis=0)[:,:2,ref]
    assert data.shape==(3,2,24)
    points=np.array([[float(q[k][m]) for k in REF] for m in ('micro_tp','fp','auroc','ap')])
    iso=np.asarray([float(a[k]['micro_at_05']) for k in REF])
    require(np.array_equal(data[1],points[:2]),'authority counts')
    return dict(arms={k:bits(q[k]['mask']) for k in names},trigger=data,full=points,iso=iso)


def exact_context(control):
    q,z,u=inp.split('test',K,p4.check())
    rows,x=s.c.scores('test',K,s.b.p5.check())
    require(q==rows,'K label order')
    y=np.asarray([bool(r['gold']) for r in q])
    divider=math.lcm(*range(1,len(y)+1))
    scale=[0]+[divider//i for i in range(1,len(y)+1)]
    base=[num(x[:,s.c.SCORED.index(a)],y,scale) for a in REF]
    den=divider*int(y.sum())
    require(max(abs(n/den-v) for n,v in zip(base,control['full'][3],strict=True))<EPS,'exact K controls')
    return y,z,u,scale,base,den


def exact_gate(ref,ap,grid,start,zcol,ctx):
    """Use integer comparisons around every AP threshold, including equality."""
    y,z,u,scale,base,den=ctx
    ok=masks(ref,'gt')(ap)
    idx=np.searchsorted(np.sort(ref),ap)
    cand=np.r_[np.sort(ref),np.inf]
    close=np.minimum(abs(cand[idx]-ap),abs(cand[idx-1]-ap))<=EPS
    changed=0
    tests=0
    cache={}
    risk=z[:,zcol]
    risk_unique=np.unique(risk)
    mapped=np.searchsorted(risk_unique,grid)
    for j in np.flatnonzero(close.any(1)):
        cells=np.flatnonzero(close[j])
        k=start+j
        lo,hi=g.LEFT[k],g.RIGHT[k]
        for pos in np.unique(mapped[cells]):
            token=(lo if pos else None,hi if pos!=len(risk_unique) else None,int(pos))
            loc=cells[mapped[cells]==pos]
            if token not in cache:
                ans=np.where(risk>=grid[loc[0]],u[:,hi],u[:,lo])
                v=num(ans,y,scale)
                mask=sum(1<<i for i,val in enumerate(base) if v>val)
                cache[token]=mask,v/den
            mask,value=cache[token]
            require(np.max(abs(ap[j,loc]-value))<EPS,'bad tie reconstruction')
            changed+=sum((int(w)^mask).bit_count() for w in ok[j,loc])
            tests+=len(loc)
            ok[j,loc]=mask
    return ok,tests,changed


def vm(ref,ct,score,ix):
    mic,fp,auc,_=ref['full']
    common=masks(mic,'gt')(ct[:,:,0])&masks(auc-TOL,'ge')(score[:,:,0])
    wins=common&masks(fp,'le')(ct[:,:,1])
    return wins,common


def perturb(ref,ct,score,group):
    keep=(BITS&group)!=0
    t=ref['trigger'][:,:,keep]
    alert=[ct[:,:,[3,4]],ct[:,:,:2],ct[:,:,[5,6]]]
    m=t[:,0].max(1)
    f=t[:,1].min(1)
    sync=np.logical_and.reduce([(v[:,:,0]>m[j])&(v[:,:,1]<=f[j]) for j,v in enumerate(alert)])
    robust=(alert[-1][:,:,0]>m.max())&(alert[0][:,:,1]<=f.min())
    equal=score[:,:,2]>ref['iso'][keep].max()
    return np.asarray([sync,robust,equal])


def axis(name,stamp):
    folder=run_dir(scan.tag(name))
    rec=load(folder/'accepted.json')
    require(rec['stamp']==stamp and rec['signal']==name and rec['run']==folder.name and
        rec['config']==hashfile(folder/'config.json') and rec['paths']==len(KEYS),'scan source')
    grids={}
    for d in DS:
        path=folder/(d+'.npy')
        require(hashfile(path)==rec['axes'][d],'axis')
        grids[d]=np.load(path,allow_pickle=False)
    grid=np.unique(np.concatenate(list(grids.values())))
    ix={d:np.searchsorted(grids[d],grid) for d in DS}
    return folder,rec,grids,grid,ix


def native(folder,rec,start,end,d):
    where=folder/'pieces'/f'{start:05d}'
    require(hashfile(where/'accepted.json')==rec['pieces'][str(start)],'piece receipt')
    piece=load(where/'accepted.json')
    require((start,end)==(piece['begin'],piece['end']) and piece['stamp']==rec['stamp'],'index/stamp')
    vals=[]
    for k in ['counts','rank']:
        f=d+'-'+k+'.npy'
        require(hashfile(where/f)==piece['files'][f],'signed data '+f)
        vals.append(np.load(where/f,allow_pickle=False))
    return vals


def regions(keep):
    change=np.diff(keep.astype(np.int8),axis=1,prepend=np.int8(0),append=np.int8(0))
    a,x=np.where(change==1)
    b,y=np.where(change==-1)
    require(np.array_equal(a,b) and np.all(y>x),'interval endpoints')
    return a,x,y


def interval(grid,left,stop):
    lo=grid[left-1] if left else -np.inf
    hi=grid[stop-1]
    return float(lo),float(hi),float(hi-lo)


def finite_frontier(cost):
    out=[]
    best=1<<32
    for k in sorted(cost):
        i,j=divmod(int(k),1000)
        if j<best:
            best=j
            out.append((i,j))
    return out


def part(bounds):
    idx,a,b=bounds
    earlier,ctx,info,stamp,verify=SHARED
    name=SIGNALS[idx]
    folder,report,nodes,grid,ix=info[name]
    started=time.process_time()
    mask={}
    nonfp={}
    inputs={}
    arms=KEYS[a:b]
    key=slice(a,b)
    output=BASE/name/f'{a:05d}'
    result=[]
    docs=[]
    for d in DS:
        ct,rv=native(folder,report,a,b,d)
        inputs[d]=(ct,rv)
        ref=earlier[d]
        if d!=K:
            mask[d],nonfp[d]=vm(ref,ct,rv,ix[d])
        else:
            mask[d],tests,changed=exact_gate(ref['full'][3],rv[:,:,1],nodes[d],a,idx,ctx)
            nonfp[d]=mask[d]
        orig=ref['arms']
        for pos,col in ((0,g.RIGHT),(-1,g.LEFT)):
            require(np.array_equal(mask[d][:,pos],[orig[scan.STATIC[j]] for j in col[key]]),'endpoint victory')
        if idx==0:
            require(np.array_equal(mask[d][:,np.searchsorted(nodes[d],2.)],
                    [orig[k] for k in scan.P4KEYS[key]]),'P4 victory drift '+d)
    joint=np.ascontiguousarray(mask[V][:,ix[V]])
    joint&=mask[M][:,ix[M]]
    both=joint==FULL
    joint&=mask[K][:,ix[K]]
    action=pop(joint)
    peaks=action.max(1)
    best=[dict(signal=name,arm=k,group=g.PROBES[k]['group'],max_wins=int(peaks[i]),
              best_states=int((action[i]==peaks[i]).sum())) for i,k in enumerate(arms)]
    for title,group in GROUPS.items():
        ok=(joint&group)==group
        count=ok.sum(1)
        ranges=np.zeros(b-a,int)
        widths=np.zeros(b-a,float)
        sync=np.zeros(b-a,int)
        robust=np.zeros(b-a,int)
        iso=np.zeros(b-a,int)
        if np.any(count):
            use=np.flatnonzero(count)
            all_flags=np.broadcast_to(ok[use],(3,len(use),len(grid))).copy()
            for d in (V,M):
                x,y=inputs[d]
                all_flags&=perturb(earlier[d],x[use],y[use],group)[:,:,ix[d]]
            sync[use],robust[use],iso[use]=all_flags.sum(2)
            rows,stops,ends=regions(ok[use])
            for j,left,stop in zip(rows,stops,ends,strict=True):
                r=use[j]
                lo,hi,width=interval(grid,left,stop)
                ranges[r]+=1
                widths[r]=max(widths[r],width)
                result.append(dict(signal=name,arm=arms[r],panel=title,first=int(left),last=int(stop-1),
                      left=lo,right=hi,width=width,states=int(stop-left),max_wins=int(action[r,left:stop].max()),
                      sync=int(all_flags[0,j,left:stop].sum()),independent=int(all_flags[1,j,left:stop].sum()),
                      iso=int(all_flags[2,j,left:stop].sum())))
        for j,v in enumerate(best):
            v.update({title+'_'+field:val for field,val in zip(('states','ranges','max_width',
                'sync','independent','iso'),(int(count[j]),int(ranges[j]),float(widths[j]),
                 int(sync[j]),int(robust[j]),int(iso[j])),strict=True)})
    eligible=np.logical_and.reduce([nonfp[d][:,ix[d]]==FULL for d in DS])
    extra=[np.maximum(0,inputs[d][0][:,:,1]-int(earlier[d]['full'][1].min())) for d in (V,M)]
    total=np.zeros((b-a,3),np.int64)
    for j in np.flatnonzero(eligible.any(1)):
        pts=np.flatnonzero(eligible[j])
        costs=extra[0][j,ix[V][pts]].astype(np.int32)*1000+extra[1][j,ix[M][pts]]
        options,cnt=np.unique(costs,return_counts=True)
        freq=dict(zip(options,cnt,strict=True))
        for ev,em in finite_frontier(freq):
            sel=pts[costs==(ev*1000+em)]
            w=np.zeros(len(grid),bool)
            w[sel]=True
            _,l,r=regions(w[None,:])
            widths=np.asarray([interval(grid,i,k)[2] for i,k in zip(l,r,strict=True)])
            k=widths.argmax()
            lo,hi,width=interval(grid,l[k],r[k])
            docs.append(dict(signal=name,arm=arms[j],extra_V=ev,extra_M=em,states=len(sel),
                   ranges=len(l),left=lo,right=hi,width=width,max_wins=int(action[j,sel].max())))
    for d in DS:
        for j,v in enumerate(best):
            v[d+'_all24']=int((mask[d][j]==FULL).sum())
    for j,v in enumerate(best):
        v.update(both=int(both[j].sum()),nonfp=int(eligible[j].sum()))
    detail={'joint':joint,**mask}
    files={k:s.rs.stable_array(output/(k+'.npy'),v,verify) for k,v in detail.items()}
    for fn,rows in (('summary',best),('frontier',docs),('intervals',result)):
        if rows:
            files[fn]=checked_csv(output/(fn+'.csv'),rows,verify)['sha256']
    mark=output/'accepted.json'
    s.rs.fixed(mark,dict(signal=name,first=a,last=b-1,stamp=stamp,files=files,tests=tests,
           changed=changed,states=int(joint.size),peak=int(peaks.max()),both=int(both.sum()),
           selected=int((joint==FULL).sum())),verify)
    print(name,a,b,'peak',int(peaks.max()),'both',int(both.sum()),'all',int((joint==FULL).sum()),
          'ranges',len(result),'ties',tests,'cpu',round(time.process_time()-started,3),flush=True)
    return name,a,hashfile(mark)


def source():
    return {k:hashfile(DIR/k) for k in ('limit_screen.py','limit_scan.py','limit_inputs.py')}


def run(workers,verify,probe=False):
    global SHARED
    stamp=scan.check()
    info={k:axis(k,stamp) for k in SIGNALS}
    controls_by_d={d:controls(d) for d in DS}
    ctx=exact_context(controls_by_d[K])
    plan=dict(scan=stamp,code=source(),signed={k:hashfile(v[0]/'accepted.json') for k,v in info.items()},
              rules=GROUPS,controls=list(REF))
    normal=BASE
    if probe:
        globals()['BASE']=ROOT/'screen-test'
    state=digest(plan)
    s.rs.fixed(BASE/'design.json',dict(plan=plan,stamp=state),verify)
    SHARED=controls_by_d,ctx,info,state,verify
    for k,v in info.items():
        s.rs.stable_array(BASE/k/'right.npy',v[3],verify)
    if probe:
        for i,a in enumerate((0,4128,8640,8832,2208)):
            part((i,a,min(a+96,len(KEYS))))
        return
    with mp.get_context('fork').Pool(workers) as pool:
        jobs=[(i,a,b) for a,b in scan.chunks() for i in range(len(SIGNALS))]
        evidence={k:{} for k in SIGNALS}
        for name,a,h in pool.imap_unordered(part,jobs):
            evidence[name][str(a)]=h
    require(check_receipts(info,evidence) and scan.check()==stamp,'screen source drift')
    s.rs.fixed(BASE/'accepted.json',dict(stamp=state,design=hashfile(BASE/'design.json'),
                pieces=evidence,axes={k:hashfile(BASE/k/'right.npy') for k in SIGNALS}),verify)
    print('completed',state,flush=True)


def check_receipts(info,evidence):
    for k in info:
        if len(evidence[k])!=len(scan.chunks()):
            return False
        for a,_ in scan.chunks():
            if evidence[k][str(a)]!=hashfile(BASE/k/f'{a:05d}'/'accepted.json'):
                return False
    return True


if __name__=='__main__':
    install()
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--probe',action='store_true')
    opt=p.parse_args()
    run(opt.workers,opt.verify,opt.probe)
