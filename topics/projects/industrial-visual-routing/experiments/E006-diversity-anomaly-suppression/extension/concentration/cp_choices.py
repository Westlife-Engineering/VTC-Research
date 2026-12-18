"""P28. One fixed replay inventory, preserving every segment and mapping duplicate selections."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import time
import numpy as np
import cp_reduce as red
from cp_reduce import (cc,cd,cm,cr,DS,V,M,K,ROOT,OUT,TAG,PAIRS,NAMES,s,p,load,run_dir,hashfile,co,pr,
                    require,install,checked_csv,csv_rows,CHUNKS,REF,DIRECTIONS,hf,masks,KEYS,PANEL,
                    RAW,FULL,NEW,IMPROVE,NR,SIDE)
from common6 import digest,sha
HERE=Path(__file__).resolve().parent
LOC=OUT/'replay'
BANK=ROOT/'replay'
PARTS=('W','G','J','Rev','L','U','Lambda','LambdaRev','Bm')
ANCHOR='H03-CP30'
POS=DIRECTIONS.index(4151)
PRIME=PAIRS.index(cd.PROBE)
OFFSETS=(0.,-.005,.005,-.01,.01,-.02,.02,-.05,.05)
VARIANTS=(('complete',FULL),('better',IMPROVE))


def interval(z,l,u):
    lower=z[l-1]if l else -np.inf
    upper=z[u]
    if l==u==0:
        chosen=z[0]
    elif l==u==len(z)-1:
        chosen=np.inf
    else:
        x=z[max(0,l-1)]
        y=z[min(len(z)-2,u)]
        chosen=(x+y)*.5
        if not lower<chosen<=upper:
            chosen=upper
    position=int(np.searchsorted(z,chosen))
    require(l<=position<=u,'midpoint')
    return float(lower),float(upper),float(chosen),position


def one(k,f,mask,tag,row,side,first,last,t0=None,offset=''):
    z=f['axis']
    m=len(z)
    name=KEYS[k]
    h,j=divmod(k,len(cm.NAMES))
    a,b=PAIRS[row]
    active,used=red.support(k,mask)
    lo,hi,t,state=interval(z,first,last)
    if t0 is not None:
        state=int(np.searchsorted(z,t0))
        require(state==first==last,'override')
        t=t0
    q=f['cuts']
    conditions=(q[:,0]==row+side*NR)&(q[:,2]<=state)&(q[:,3]>=state)
    rules=set(q[conditions,1])
    flag=int(FULL in rules)
    if tag in ('complete','better'):
        require(flag and (tag!='better'or IMPROVE in rules),'representative identity')
    count=int(used[side,state])
    total=int(used[0,0])
    mode='base'if count==0 else'H' if count==total else'middle' if 20*min(count,total-count)>=total else'near'
    rid=masks.route(np.int32(row),active[side,state])
    def endpoint(v):
        return v if np.isfinite(v)else '+inf' if v>0 else '-inf'
    return dict(group=tag,cell=name,gate=NAMES[h],code=cm.NAMES[j],row=row,
       arm=f'HF{DIRECTIONS[row]+1:05}',low=a,high=b,side=SIDE[side],offset=offset,
       first=first,last=last,states=last-first+1,left=endpoint(lo),right=endpoint(hi),t=endpoint(t),state=state,
       position=mode,triggered=total,upper=count,changed=total-count,route=int(rid),
       base24=int(f['gated'][row,RAW]),base_full=int(f['gated'][row,FULL]),
       raw=int(RAW in rules),full=flag,new=int(NEW in rules),better=int(IMPROVE in rules))


def cases(stamp):
    meta=load(red.BUNDLE/'accepted.json')
    require(meta['spec']==red.spec(stamp),'reduced evidence')
    mask=masks.read(stamp)
    groups=defaultdict(list)
    for k,cell in enumerate(KEYS):
        f=red.read(cell,meta)
        for tag,cond in VARIANTS:
            q=f['cuts']
            for line,_,a,b in q[q[:,1]==cond]:
                side,row=divmod(int(line),NR)
                groups[tag].append(one(k,f,mask,tag,row,side,int(a),int(b)))
        if cell==ANCHOR:
            for off in OFFSETS:
                t=.35+off
                pos=int(np.searchsorted(f['axis'],t))
                groups['grid'].append(one(k,f,mask,'grid',POS,0,pos,pos,t,off))
    require(all(sum(r['states']for r in groups[tag])==meta['total'][j]for tag,j in VARIANTS),'interval count')
    require(groups['grid'][0]['better']==1,'first observed')
    rows=groups['complete']+groups['better']+groups['grid']
    a,b=PAIRS[PRIME]
    for gate in NAMES:
        for side in SIDE:
            base={k:'' for k in rows[0]}
            base.update(group='median',cell=gate+'-CP15',gate=gate,code='CP15',row=PRIME,
                  arm=f'HF{DIRECTIONS[PRIME]+1:05}',low=a,high=b,side=side,t='median')
            rows.append(base)
    return [dict(case=f'CQ{i+1:05}',**r)for i,r in enumerate(rows)]


def inputs():
    base=run_dir(TAG)
    require(hashfile(base/'inputs.npz')==load(base/'inputs.json')['indicators'],'mask input')
    with np.load(base/'inputs.npz')as f:
        gates=np.concatenate([f[f'{ph}-{d}-trigger']for ph,d in masks.ORDER],axis=1)
        vals=np.concatenate([f[f'{ph}-{d}-values']for ph,d in masks.ORDER])
        med=np.concatenate([f[f'{ph}-{d}-median']for ph,d in masks.ORDER])
        stops=np.cumsum([f[f'{a}-{b}-trigger'].shape[1]for a,b in masks.ORDER])
    return gates,vals,med,stops


def switches(r,gates,vals,med):
    h=NAMES.index(r['gate'])
    j=cm.NAMES.index(r['code'])
    t=med[:,j]if r['group']=='median' else float(r['t'])
    on=gates[h]
    split=vals[:,j]>=t
    high=on&(split if r['side']==SIDE[0]else ~split)
    if r['group']!='median':
        require(on.sum()==int(r['triggered'])and high.sum()==int(r['upper']),'mask size')
    return high,on,(on&~high)


def targets(r,high,on,other):
    a,b=r['low'],r['high']
    c,d=cd.PROBE
    use=np.zeros_like(on)
    return ((a,b,high),(a,b,on),(a,b,other),(b,a,high),(a,a,use),(b,b,use),
            (c,d,high),(d,c,high),(a,b,high))


def prepare(rows):
    gates,vals,med,stops=inputs()
    keys={}
    assigned={}
    columns=[]
    actual=[]
    aliases=[]
    def add(a,b,role,sel):
        # Bm is directional even for complementary selectors. W and its exact reverse are identical.
        is_mean=role=='Bm'
        if a==b or not sel.any():
            b=a
            is_mean=False
            sel=np.zeros_like(sel)
        elif sel.all() and not is_mean:
            a=b
            sel=np.zeros_like(sel)
        if not is_mean and a>b:
            a,b=b,a
            sel=~sel
        bits=np.packbits(sel,bitorder='little').tobytes()
        ident=(is_mean,a,b,bits)
        if ident not in keys:
            key=a if a==b else ('CM'if is_mean else'CW')+f'{len(keys)+1:05}'
            keys[ident]=key
            columns.append(dict(column=len(actual),arm=key,mode='Bm' if is_mean else 'static' if a==b else 'W',
                    low=a,high=b,used=int(sel.sum()),mask=sha(bits)))
            actual.append(sel)
        return keys[ident]
    zero=np.zeros(len(vals),bool)
    for c in REF:
        add(c,c,'L',zero)
    high_masks=[]
    for r in rows:
        high,on,other=switches(r,gates,vals,med)
        high_masks.append(high)
        if r['group']=='median':
            r.update(triggered=int(on.sum()),upper=int(high.sum()),changed=int(other.sum()))
        item=dict(case=r['case'])
        for k,(a,b,mask)in zip(PARTS,targets(r,high,on,other),strict=True):
            item[k]=add(a,b,k,mask)
        aliases.append(item)
        if r['route']!='' and high.any()and not high.all():
            require(assigned.setdefault(r['route'],item['W'])==item['W'],'canonical state')
    require(tuple(r['arm']for r in columns[:24])==REF and len(set(r['arm']for r in columns))==len(columns)
       and len(set(assigned.values()))==len(assigned),'column identities')
    return columns,aliases,dict(column_mask=np.stack(actual),selected=np.stack(high_masks),stops=stops)


def create(verify):
    install()
    stamp=cr.check()
    rows=cases(stamp)
    columns,aliases,arrays=prepare(rows)
    print(Counter(r['group']for r in rows),Counter(r['mode']for r in columns),flush=True)
    files={k:checked_csv(LOC/(k+'.csv'),v,verify)for k,v in (('locations',rows),('columns',columns),('aliases',aliases))}
    key=p.compress(BANK/'mask.npz',arrays,verify)
    require(stamp==cr.check(),'P28 census')
    s.rs.fixed(BANK/'accepted.json',dict(stamp=stamp,design=hashfile(HERE/'REPLAY.md'),code=hashfile(__file__),
            parent=hashfile(red.BUNDLE/'accepted.json'),files=files,masks=key,order=[list(v)for v in masks.ORDER]),verify)
    print(files,flush=True)


def inventory(stamp):
    meta=load(BANK/'accepted.json')
    require(meta['stamp']==stamp and meta['design']==hashfile(HERE/'REPLAY.md')and meta['code']==hashfile(__file__)
            and meta['parent']==hashfile(red.BUNDLE/'accepted.json') and meta['masks']==hashfile(BANK/'mask.npz')and
            all(hashfile(LOC/(k+'.csv'))==a['sha256']for k,a in meta['files'].items()),'representative provenance')
    return tuple(csv_rows(LOC/(k+'.csv')) for k in ('locations','columns','aliases'))


if __name__=='__main__':
    cmd=ArgumentParser()
    cmd.add_argument('--verify',action='store_true')
    create(cmd.parse_args().verify)
