"""P29. Recover declared midpoints and both real and simplified score paths from authenticated cells."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import tri_run as run
import tri_engine as engine
import tri_data as td
import cp_replay as prior
from tri_data import (DS,V,M,K,REF,TOL,require,load,digest,keyset,hashfile,cd,cm,run_dir,OUT,ROOT,
                      TAG,HERE,TRIPLES,CHOICES,CHUNKS,p,s,install,checked_csv,NAMES)
from common6 import sha

ROLES=('W','W2','W2B','GU','GB','Rev','L','U','B','Bm')
TARGETS=('full_all','drop_all','drop_U_W2')
# row indices are zero based; thresholds partition the joint H support into right-closed cells.
EARLY=(('H04-CP48',5967,1,703,743,'inside_all',.01185,(.0001,.0005,.001,.002,.005)),
       ('H03-CP30',1692,1,2307,2619,'inside_drop_U_W2',.4136,(.001,.005,.01,.02,.05)))
STEPS=('first','complete')
UNION=tuple(dict.fromkeys((*CHOICES,*REF)))
IDS={x:i for i,x in enumerate(UNION)}
PAN=engine.PANEL
PHASES=('cal','test')
ORDER=tuple((ph,d) for d in DS for ph in PHASES)
PARTS=tuple(dict.fromkeys((*TARGETS,'raw','spare_iso_omit','inside','drop_both','full_U_W2',
                          'inside_all','inside_drop_U_W2','inside_drop_all','over_U','over_B','over_W2')))


def index(name):
    return next(j for j,(a,b) in enumerate(CHUNKS) if a<=name<b)


def read_parent(stamp,stage):
    base=run_dir(TAG)
    meta=load(base/'inputs.json')
    parent=run_dir(cd.TAG)
    require(meta['stamp']==stamp and meta['run']==base.name and meta['config']==hashfile(base/'config.json')
         and meta['axis_input']==hashfile(parent/'inputs.npz')
         and all(v['sha256']==hashfile(OUT/(k+'.csv'))for k,v in meta['tables'].items()),'P29 inputs')
    rec=load(base/'accepted.json') if stage=='complete' else None
    if rec is not None:
        require(rec['stamp']==stamp and rec['run']==base.name and rec['inputs']==hashfile(base/'inputs.json')
                and rec['stats']['states']==run.TOTAL,'P29 final grid')
    return base,meta,rec


def axes(base,stamp,key,manifest):
    folder=base/'cells'/key
    digest_axis=hashfile(folder/'axes.npz')
    receipt=None
    if manifest is not None:
        receipt=load(folder/'accepted.json')
        require(hashfile(folder/'accepted.json')==manifest['grid'][key] and receipt['stamp']==stamp
             and receipt['key']==key and digest_axis==receipt['axis'],'P29 axes '+key)
    with np.load(folder/'axes.npz',allow_pickle=False)as f:
        axis={k:f[k]for k in f.files}
    z=axis['joint']
    require(np.isposinf(z[-1])and np.array_equal(z,np.unique(np.concatenate([axis[d]for d in DS])))and
           np.all(axis['used'].sum(0)==axis['used'][0,0]),'shared transitions')
    return folder,digest_axis,axis,receipt


def receipt_for(folder,stamp,a,b,axis,receipt):
    path=folder/f'{a:05}.json'
    record=load(path)
    h=hashfile(path)
    require(record['scope']==dict(key=folder.name,first=a,stop=b,axis=axis,stamp=stamp,
               spot=record['scope']['spot'])and (receipt is None or h==receipt['pieces'][str(a)]),
            'P29 block identity')
    return record,h


def open_piece(folder,a,record):
    path=folder/f'{a:05}.npz'
    require(record['bytes']==path.stat().st_size and record['sha256']==hashfile(path),'P29 block')
    return np.load(path,allow_pickle=False)


def numeric(t):
    return str(t) if not np.isfinite(t) else float(t)


def materialize(key,axis,spans,line,row,side,first,last,scope,t0=None,offset=''):
    z=axis['joint']
    low,up,mid=TRIPLES[row]
    lo,hi,t,state=prior.choices.interval(z,first,last)
    if t0 is not None:
        t=t0
        state=int(np.searchsorted(z,t))
        require(first==last==state,'point location')
    ix=(spans[:,0]==line)&(spans[:,2]<=state)&(spans[:,3]>=state)
    active={PAN[q]for q in spans[ix,1]}
    require(scope=='grid' or scope in active,'interval condition')
    upper=int(axis['used'][side,state])
    total=int(axis['used'][0,0])
    return dict(scope=scope,cell=key,row=int(row),trial=f'TR{row+1:05}',side=td.LABEL[side],
         low=low,upper=up,other=mid,first=int(first),last=int(last),size=int(last-first+1),
         left=numeric(lo),right=numeric(hi),t=numeric(t),offset=offset,state=state,H=total,
         U=upper,B=total-upper,interior=int(min(upper,total-upper)*20>=total),
         **{k:int(k in active) for k in PARTS})


def select(key,axis,f,a,b,stage):
    z=axis['joint']
    spans=f['spans']
    n=b-a
    if stage=='first':
        for cell,row,side,i,j,scope,start,diffs in EARLY:
            if key!=cell or not a<=row<b:
                continue
            line=row-a+side*n
            require((np.all(spans==[line,PAN.index(scope),i,j],axis=1)).sum()==1,'signed early segment')
            yield line,materialize(key,axis,spans,line,row,side,i,j,scope)
            for offset in (0.,*(sign*diff for diff in diffs for sign in (-1.,1.))):
                t=start+offset
                position=int(np.searchsorted(z,t))
                yield line,materialize(key,axis,spans,line,row,side,position,position,'grid',t,offset)
    else:
        for k in TARGETS:
            for line,_,i,j in spans[spans[:,1]==PAN.index(k)].astype(int):
                side,offset=divmod(int(line),n)
                yield line,materialize(key,axis,spans,line,a+offset,side,int(i),int(j),k)


def expected(axis,f,picks):
    lines=np.asarray([v for v,_ in picks],np.int64)
    states=np.asarray([v['state']for _,v in picks],np.int64)
    shared=axis['joint'][states]
    data={}
    for d in DS:
        at=np.searchsorted(axis[d],shared)
        data[d]=np.column_stack((f[d+'_counts'][lines,at],f[d+'_rank'][lines,at]))
        require(data[d].shape==(len(picks),13),'readouts')
    return data


def locations(stamp,stage):
    base,meta,rec=read_parent(stamp,stage)
    table=[]
    values=defaultdict(list)
    dependencies={}
    for i,j in td.KEYS:
        key=td.keyname(i,j)
        early=[v[1]for v in EARLY if v[0]==key]
        if stage=='first'and not early:
            continue
        folder,h,axis,cell=axes(base,stamp,key,rec)
        if cell and not any(cell['stats'][k]for k in TARGETS):
            continue
        for a,b in CHUNKS:
            if stage=='first'and not any(a<=r<b for r in early):
                continue
            doc,signature=receipt_for(folder,stamp,a,b,h,cell)
            if cell and not any(doc['stats'][k]for k in TARGETS):
                continue
            with open_piece(folder,a,doc)as f:
                picks=list(select(key,axis,f,a,b,stage))
                require(picks,'expected intervals')
                data=expected(axis,f,picks)
                for d in DS:
                    values[d].append(data[d])
                for _,row in picks:
                    table.append(dict(case=('TE' if stage=='first' else 'TC')+f'{len(table)+1:05}',**row))
                dependencies[key+'/'+str(a)]=signature
    if rec is not None:
        for k in TARGETS:
            require(sum(r['size']for r in table if r['scope']==k)==rec['stats'][k],'coverage '+k)
    else:
        require(len(table)==24,'early probes')
    return table,{d:np.vstack(v) for d,v in values.items()},dependencies,meta


def route(t,h,z,side):
    high=z>=t
    return np.where(h,np.where(high if side==td.LABEL[0]else ~high,1,2),0).astype(np.uint8)


def roles(row):
    a,b,c=tuple(IDS[row[k]]for k in ('low','upper','other'))
    return dict(W=(a,b,c),W2=(a,b,a),W2B=(a,a,c),GU=(a,b,b),GB=(a,c,c),Rev=(a,c,b),L=(a,)*3,
                U=(b,)*3,B=(c,)*3,Bm=(a,b,c))


def routes(rows,meta):
    size=[]
    selected=[]
    with np.load(run_dir(cd.TAG)/'inputs.npz',allow_pickle=False)as f:
        for ph,d in ORDER:
            q=td.cohort(d,ph)[1]
            require(keyset(q)==meta['order'][ph+'-'+d],'cohort order')
            hh,zz=(f[ph+'-'+d+'-'+k]for k in ('trigger','values'))
            local=np.empty((len(rows),len(q)),np.uint8)
            for j,r in enumerate(rows):
                gate,code=r['cell'].split('-')
                local[j]=route(float(r['t']),hh[NAMES.index(gate)],zz[:,cm.NAMES.index(code)],r['side'])
            size.append(len(q))
            selected.append(local)
    full=np.concatenate(selected,axis=1)
    for k in (1,2):
        require(np.array_equal((full==k).sum(1),[r['U'if k==1 else'B'] for r in rows]),'U and B count')
    return full,np.cumsum(size)


def assign(rows,meta):
    branches,stops=routes(rows,meta)
    instructions=[]
    slots={}
    columns=[]
    aliases=[]
    def add(indices,mode='W',base=0):
        # Bm depends on its base answer even if all observed rows happen to lie in H.
        token=(mode,int(base),sha(indices.tobytes()))
        if token in slots:
            n=slots[token]
            require(np.array_equal(instructions[n],indices),'assignment collision')
        else:
            n=len(instructions)
            slots[token]=n
            instructions.append(indices)
            arm=UNION[int(indices[0])] if mode=='W'and np.all(indices==indices[0]) else ''
            columns.append(dict(col=n,arm=arm if arm in REF else f'QR{n+1:05}',static=arm,mode=mode,
                             base=CHOICES[base]if mode=='Bm'else'',assignment=token[2]))
        return n
    for a in REF:
        add(np.full(stops[-1],IDS[a],np.uint8))
    for row,mask in zip(rows,branches,strict=True):
        amap={}
        for k,v in roles(row).items():
            if k=='Bm' and IDS['I_12'] in v:
                amap[k]=-1
                continue
            indices=np.asarray(v,np.uint8)[mask]
            amap[k]=add(indices,'Bm',v[0]) if k=='Bm'else add(indices)
        aliases.append(dict(case=row['case'],**amap))
    require(len(UNION)<256 and list(ROLES)==list(roles(rows[0]))and
            [r['arm']for r in columns[:len(REF)]]==list(REF),'column names')
    return columns,aliases,dict(branches=branches,stops=stops,instructions=np.stack(instructions))
