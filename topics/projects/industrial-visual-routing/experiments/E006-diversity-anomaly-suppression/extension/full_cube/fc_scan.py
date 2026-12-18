"""P40. Complete L x U x B cube, across the fixed two-threshold gates."""
from itertools import product
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
import fc_inputs as f
import fc_kernel as native
from fc_inputs import (h,DS,ARMS,REF,TOL,EPS,ENDPOINT,TRIPLES,RISKS,require,digest,hashfile,run_dir,
                        load,R,HERE,catalog,protocol,inputs)

V,M,K=DS
p,ev=h.p,h.ev
THRESHOLDS=(.75,1.1663,1.2,1.25,1.29,1.75)
SPLITS=(.40,.435,.44,.47)
GATES=(tuple(product(range(len(RISKS)),THRESHOLDS,SPLITS))+
       tuple(product(range(len(RISKS)),THRESHOLDS,(.325,.35,.36,.4))))
WIDTH=len(ARMS)
TILE=4
CHECK=4096
FIELDS=h.FIELDS
PREFIX='all-action-cube'
ROOT=R/'extension/full_cube'
OUT=HERE/'results'
LOCK=ROOT/'protocol.json'
PREVIOUS=np.array([[ENDPOINT[name]for name in triple]for triple in TRIPLES],np.uint16)
LEGACY=np.array([[ENDPOINT[row[tag]]for tag in ('low','concentrated','diffuse')]
                 for row in h.g.labels()],np.uint16)
require(len(GATES)==144 and WIDTH==341 and WIDTH**3*len(GATES)==5709862224 and len(LEGACY)==540,'P40 total')


def key(gate):
    z,t,u=GATES[gate]
    return dict(gate=gate,risk=RISKS[z],t=t,u=u,cp='CP31' if gate<72 else 'CP30')


def positions(triples,a=WIDTH):
    indices=triples.astype(np.int64)
    return (indices[:,0]*a+indices[:,1])*a+indices[:,2]


def coordinates(indices,a=WIDTH):
    x=np.asarray(indices,np.int64)
    return np.column_stack((x//(a*a),x//a%a,x%a)).astype(np.uint16)


@lru_cache(maxsize=1)
def controls():
    _,receipt=h.pre.check()
    return receipt


@lru_cache(maxsize=6)
def earlier(axis,u):
    label=h.g.NAMES[h.g.SETTINGS.index((RISKS[axis],'CP30','absolute',u))]
    stored=h.pre.read(label,controls())
    return label,stored


def grouping(part,d,gate):
    if gate<72:
        return native.branches(part,*GATES[gate])
    a,t,u=GATES[gate]
    _,stored=earlier(a,u)
    main=np.concatenate([stored[k+'-'+d][idx]for k,idx in zip(('cal','test'),part.indices,strict=True)])
    side=np.concatenate([stored[k+'-'+d+'-concentrated'][idx]for k,idx in zip(('cal','test'),part.indices,strict=True)])
    require(np.array_equal(main,part.risk[:,a])and np.isin(side,(0,1)).all(),'P31 aligned gates')
    return np.where(main<t,0,np.where(side,1,2)).astype(np.uint8)


def prepare(data):
    return {d:[native.prepare(part,WIDTH) for part in data.products[d]] for d in DS}


def base(data,gate,start=None):
    groups={}; ranking={}; alarms={}
    for d in DS:
        parts=data.products[d]
        groups[d]=[grouping(q,d,gate) for q in parts]
        a=np.zeros((WIDTH,WIDTH,WIDTH,6),np.int16) if d!=K else None
        rank=None
        for g,q in zip(groups[d],parts,strict=True):
            x=np.ascontiguousarray(q.scores[:,:WIDTH])
            r=native.product_scores(x,q.n,q.y,g,a,d==K)
            if rank is None:
                rank=r
            else:
                require(d!=K,'one K product')
                for j in range(2):
                    rank[j]+=r[j]
        if d!=K:
            alarms[d]=a
            for r in rank:r/=len(parts)
        ranking[d]=rank
        if start is not None:
            print('cube',d,gate,round(time.monotonic()-start,2),flush=True)
    return groups,alarms,ranking


def k_decisions(data,group,triple,ap,mode,memo):
    ref=data.references[K]['ap'][mode]
    thresholds=np.sort(ref)
    where=np.searchsorted(thresholds,ap)
    appended=np.r_[thresholds,np.inf]
    uncertain=np.flatnonzero(np.minimum(np.abs(ap-appended[where]),np.abs(ap-appended[where-1]))<=EPS)
    mask=ev.masks(ref,'gt')(ap)
    part,=data.products[K]
    active=group[part.n:]
    labels=np.arange(len(part.y))+part.n
    numer=data.exact.numerators[mode]
    changes=0
    for j in uncertain:
        ids=triple[j]
        score=part.scores[labels,ids[active]]
        if mode:score=f.merge(score)
        code=score.tobytes()
        if code not in memo:
            value=data.exact.numerator(score,part.y)
            memo[code]=(sum(1<<k for k,v in enumerate(numer)if value>v),value/data.exact.denominator)
        m,prec=memo[code]
        require(abs(ap[j]-prec)<=EPS,'K exact')
        changes+=(int(mask[j])^m).bit_count()
        mask[j]=m
    return mask,(len(uncertain),changes)


def raw_summary(data,groups,prepared,triples):
    records={}
    for d in DS:
        detail=np.stack([native.detail(row,g,triples)for row,g in zip(prepared[d],groups[d],strict=True)],axis=1)
        values=detail.sum(1)
        values[:,[7,8,10,11]]/=len(groups[d])
        values[:,[9,12]]/=h.hf.DEN[d]
        records[d]=values
        if d!=K:
            spec=data.references[d]['omission']
            margin=f.omission_margins(detail[:,:,[0,1,2,7,8,9]],spec)
            records[d+'_minimum']=margin.min(1)
    return records


def flags(data,values,merged):
    spare=merged.copy()
    iso=np.ones_like(merged); omit=iso.copy(); adverse=iso.copy();fp=iso.copy(); both=iso.copy()
    for d in (V,M):
        v=values[d]
        ref=data.references[d]
        alarm=ref['alarm']
        for j,(t,x)in enumerate(((0,1),(5,6),(3,4))):
            spare&=(v[:,t]>=alarm[j,0].max()+2)&(v[:,x]<alarm[j,1].min())
        iso&=v[:,9]>ref['iso'].max()
        adverse&=(v[:,5]>alarm[:,0].max())&(v[:,4]<=alarm[:,1].min())
        low=values[d+'_minimum']
        omit&=h.pr.rs.ok(low)
        fp&=low[:,1]>=1
        both&=(low[:,0]>=2)&(low[:,1]>=1)
    full=spare&iso&omit
    lst=(merged,spare,iso,omit,adverse,spare&iso,merged&iso&omit,full,full&fp,full&both)
    return sum(a.astype(np.uint16)<<i for i,a in enumerate(lst))


def proof(data,groups,prepared,triples,merged,current):
    error=0.; parts=[]
    for a in range(0,len(triples),CHECK):
        take=triples[a:a+CHECK]
        j=slice(a,a+CHECK)
        v=raw_summary(data,groups,prepared,take)
        for d in (V,M):
            count,rank=current[d]
            require(np.array_equal(v[d][:,native.COLS],count[j]),'all selected calibration positions')
            error=max(error,float(np.abs(v[d][:,[7,10]]-rank[j]).max()))
        error=max(error,float(np.abs(v[K][:,[8,11]]-current[K][j]).max()))
        require(error<=TOL,'all selected rank positions')
        conditions=flags(data,v,merged[a:a+CHECK])
        parts.append((v,conditions))
    return {k:np.concatenate([v[k]for v,_ in parts])for k in parts[0][0]},np.concatenate(
        [q for _,q in parts]),error


def p34(data,gate):
    axis,t,u=GATES[gate]
    name=RISKS[axis]
    ui=int(np.searchsorted(data.axes[f.CP],u))
    ti=int(np.searchsorted(data.axes[name],t))
    start=ui//h.BATCH*h.BATCH
    stop=min(start+h.BATCH,len(data.axes[f.CP]))
    loaded=f.surface.read(f.surface.open_grid(),(name,start,stop))
    at=((ui-start)*len(TRIPLES)+np.arange(len(TRIPLES)))*len(data.axes[name])+ti
    rows=np.searchsorted(loaded['change'],at,side='right')-1
    return loaded['decisions'][rows],loaded['conditions'][rows],loaded,(ui,ti)


def compare_earlier(data,gate,code,arr):
    a,t,u=GATES[gate]
    name,src=earlier(a,u)
    state=int(np.searchsorted(src['joint'],t))
    require(np.array_equal(src['joint'],data.axes[RISKS[a]]),'P31 t axes')
    parent=run_dir(h.g.TAG)
    receipt=load(parent/'accepted.json')
    path=parent/'signals'/name
    rec=load(path/'accepted.json')
    require(hashfile(path/'accepted.json')==receipt['signals'][name],'P31 gate parent')
    ids=positions(LEGACY)
    anchors=[]
    for i,j in h.g.CHUNKS:
        root=path/('%04d.npz'%i)
        marker=root.with_suffix('.json')
        require(hashfile(marker)==rec['pieces'][str(i)]and hashfile(root)==load(marker)['sha256'],'P31 gate piece')
        with np.load(root,allow_pickle=False)as z:
            indices=np.searchsorted(z['joint_first'],np.arange(j-i)*len(src['joint'])+state,side='right')-1
            old=z['joint_values'][indices].astype(np.uint64)
            tags=old[:,3].copy()
            for k in range(3):
                tags|=old[:,k]<<(24+k*12)
            anchors.append(tags)
    want=np.concatenate(anchors)
    require(np.array_equal(code[ids],want),'P31 540 joint answers')
    row=np.arange(len(ids))*len(src['joint'])+state
    ref={k:h.pre.contains(src['segments'],len(src['joint']),h.g.PANEL.index(k),row)for k in FIELDS}
    take=ref['raw']
    pointer=np.searchsorted(arr['raw'],ids[take])
    require(np.array_equal(arr['raw'][pointer],ids[take])and np.array_equal(take,(want&ev.FULL)==ev.FULL),'P31 raw match')
    for i,name in enumerate(FIELDS[4:]):
        require(np.array_equal((arr['conditions'][pointer]&(1<<i))>0,ref[name][take]),'P31 '+name)
    old=src['state']==state
    selected=src['line'][old]
    full=np.searchsorted(arr['full'],ids[selected])
    require(np.array_equal(selected,np.flatnonzero(ref['spare_iso_omit']))and
            np.array_equal(arr['full'][full],ids[selected]),'P31 complete coverage')
    for d in DS:
        for suffix in ('_counts','_rank')+(('_minimum',)if d!=K else ()):
            x=arr[d+suffix][full]
            y=src[d+suffix][old]
            require(np.array_equal(x,y)if suffix=='_counts'else np.allclose(x,y,rtol=0,atol=TOL),'P31 original readout')
    return len(want),int(take.sum()),len(selected)


def compare(data,gate,code,arr):
    if gate>=72:return compare_earlier(data,gate,code,arr)
    ids=positions(PREVIOUS)
    want,cond,old,(ui,ti)=p34(data,gate)
    require(np.array_equal(code[ids],want),'P34 joint and 12 readings')
    eligible=(want&np.uint64(ev.FULL))==ev.FULL
    where=np.searchsorted(arr['raw'],ids[eligible])
    require(np.array_equal(arr['raw'][where],ids[eligible])and
            np.array_equal(arr['conditions'][where],cond[eligible]),'P34 raw positions')
    mask=(old['state']==ti)&(old['u']==ui)
    row=old['line'][mask]
    here=np.searchsorted(arr['full'],ids[row])
    require(np.array_equal(row,np.flatnonzero(cond&128))and
            np.array_equal(arr['full'][here],ids[row]),'P34 full')
    for d in DS:
        for suffix in ('_counts','_rank')+(('_minimum',)if d!=K else ()):
            a=arr[d+suffix][here]
            b=old[d+suffix][mask]
            require(np.array_equal(a,b) if suffix=='_counts'else np.allclose(a,b,atol=TOL,rtol=0),
                    'P34 overlap '+d+suffix)
    return len(ids),int(eligible.sum()),len(row)


def evaluate(data,gate,prepared,verbose=False):
    start=time.monotonic()
    groups,count,rank=base(data,gate,start if verbose else None)
    import fc_panel
    for d in (V,M):rank[d]=np.stack(rank[d])
    tables=fc_panel.prepare(data)
    stats=dict(states=WIDTH**3,**{k:0 for k in FIELDS},ties0=0,ties1=0,changes0=0,changes1=0)
    code=np.zeros(WIDTH**3,np.uint64)
    outputs=[]; worst=0.; cache=({},{}); spot=0
    fingerprint=sha256()
    for d in DS:
        for v in (*groups[d],*rank[d],*([count[d]] if d!=K else [])):
            fingerprint.update(memoryview(np.ascontiguousarray(v)).cast('B'))
    rng=np.random.default_rng(619239+gate)
    for lo in range(0,WIDTH,TILE):
        hi=min(WIDTH,lo+TILE)
        q,take,v,conditions,err,audit=fc_panel.segment(data,groups,count,rank,prepared,lo,hi,tables,cache,rng)
        raw=q&ev.FULL
        begin=lo*WIDTH*WIDTH
        code[begin:hi*WIDTH*WIDTH]=q
        for field,number in audit.items():stats[field]+=number
        for name,mask in zip(FIELDS[:4],(*ev.GROUPS.values(),h.HOST),strict=True):
            stats[name]+=int(np.count_nonzero((raw&mask)==mask))
        worst=max(worst,err)
        spot+=12
        full=(conditions&128)>0
        record=dict(raw=(take+begin).astype(np.uint32),conditions=conditions,
                    full=(take[full]+begin).astype(np.uint32))
        for d in DS:
            x=v[d][full]
            record[d+'_counts']=x[:,:7].astype(np.int16)
            record[d+'_rank']=x[:,7:]
            if d!=K:record[d+'_minimum']=v[d+'_minimum'][full]
        for i,name in enumerate(FIELDS[4:]):
            stats[name]+=int(np.count_nonzero(conditions&(1<<i)))
        outputs.append(record)
        if verbose and (lo==0 or hi%64==0 or hi==WIDTH):
            print('direct',gate,lo,hi,stats['raw'],stats['spare_iso_omit'],worst,round(time.monotonic()-start,2),flush=True)
    arr={k:np.concatenate([r[k]for r in outputs])for k in outputs[0]}
    require(len(arr['raw'])==stats['raw']and len(arr['full'])==stats['spare_iso_omit']and
       np.all(arr['raw'][1:]>arr['raw'][:-1])and np.array_equal(arr['raw'][(arr['conditions']&128)>0],arr['full']),
       'P40 global order')
    stats['prior'],stats['prior_raw'],stats['prior_full']=compare(data,gate,code,arr)
    stats.update(spot=spot,diagonal=WIDTH,delta=worst)
    arr['decisions']=code
    return arr,stats,fingerprint.hexdigest()
