"""P28. All trigger, field, direction and matched-activation summaries with exact decision counts."""
from argparse import ArgumentParser
import time
import numpy as np
from collections import Counter,defaultdict
import cp_choices as ch
from cp_choices import (cc,cd,cm,cr,DS,V,M,K,ROOT,OUT,TAG,PAIRS,NAMES,s,p,load,run_dir,hashfile,co,pr,
              require,install,checked_csv,csv_rows,CHUNKS,REF,DIRECTIONS,hf,masks,KEYS,PANEL,LOC,
              digest,BANK,HERE,PARTS,red,FULL,RAW,NR,NEW,IMPROVE,SIDE)
DEST=OUT/'panorama'
FLAGS=tuple(co.FILTERS)+PANEL[-4:]
NRULE=len(PANEL)
TYPES=('counts','middle','runs')
WITNESS=(ch.PRIME,int(masks.REVERSE[ch.PRIME]))


def write(name,data,verify):
    x=checked_csv(DEST/(name+'.csv'),data,verify)
    require(x['bytes']<4900000,name)
    print(name,x['rows'],x['bytes'],flush=True)


def compact(a):
    return {rule+'_'+n:v for n,row in zip(TYPES,a,strict=True)for rule,v in zip(PANEL,row,strict=True)}


def line_summary(arr,g):
    for j,name in enumerate(PANEL):
        take=arr[0,:,:,j]>0
        i,k=take.nonzero()
        yield dict(rule=name,states=arr[0,:,:,j].sum(),middle=arr[1,:,:,j].sum(),
            runs=arr[2,:,:,j].sum(),lines=len(k),cells=take.any(1).sum(),directions=take.any(0).sum(),
            low=len({PAIRS[t][0]for t in np.unique(k)}),high=len({PAIRS[t][1]for t in np.unique(k)}),
            gates=len({g[a] for a in np.unique(i)}))


def state_pairs(key,ref,bank,f):
    k=KEYS.index(key)
    ids,used=red.support(k,bank)
    side,row=divmod(f['line'].astype(np.int32),NR)
    state=f['state'].astype(np.int32)
    active=used[side,state]
    bound=int(used[0,0])
    require(active.min(initial=1)>0 and active.max(initial=0)<masks.N,'no static winner')
    identity=masks.route(row,ids[side,state])
    # Coalesce equal selections only after checking the complement on swapped endpoints.
    same=np.isin(ids[side,state]>>1,bank['original']>>1,kind='sort')
    middle=(20*active>=bound)&(20*(bound-active)>=bound)
    flags=f['flags']
    bits=flags.astype(np.int64)+(middle.astype(np.int64)<<16)+(same.astype(np.int64)<<17)
    pack=(identity<<18)|bits
    require(np.all(pack>=0)and np.array_equal(pack>>18,identity),'route capacity')
    for j,keyname in enumerate(FLAGS):
        keep=(flags&(1<<j))!=0
        which=PANEL.index(keyname)
        if keyname=='improve_H':
            # The complete table covers all decisions, including failures against the 24 controls.
            require(int(keep.sum())<=f['counts'][:,:,which].sum(),'novelty bound')
            continue
        require(int(keep.sum())==f['counts'][:,:,which].sum() and
               int((keep&middle).sum())==f['middle'][:,:,which].sum(),'role tally '+keyname)
    return pack


def unique(pack,bank,catalogue,verify):
    pack.sort()
    # Word layout = direction and canonical assignment, 2 qualifiers, and 16 predicates.
    first=np.r_[0,np.flatnonzero((pack[:-1]>>18)!=(pack[1:]>>18))+1]
    u=np.bitwise_or.reduceat(pack,first)
    v=np.bitwise_and.reduceat(pack,first)
    require(np.all(((u^v)&4095)==0) and np.all((u^v)&(1<<17)==0),'duplicate route score')
    gates=load(masks.DEST/'accepted.json')['stats']
    n=(gates['up_to_complement']-1)*NR+len({k for a in PAIRS for k in a})
    print('all distinct',n,'raw',len(first),flush=True)
    out=[]
    for j,name in enumerate(FLAGS):
        idx=PANEL.index(name)
        keep=(u&(1<<j))>0
        mid=(pack&((1<<16)|(1<<j)))==((1<<16)|(1<<j))
        ids=np.bitwise_or.reduceat(mid,first)
        overlap=(u&(1<<17))>0
        firstonly=(v&(1<<j))>0
        raw_count=int(((pack>>j)&1).sum())
        if name!='improve_H':
            require(mid.sum()==catalogue['central'][idx]and raw_count==catalogue['total'][idx],'middle total')
        require(firstonly.sum()<=keep.sum(),'common predicate')
        out.append(dict(rule='raw_improve_H'if name=='improve_H'else name,possible=cr.TOTAL,distinct_possible=n,states=raw_count,
           unique=int(keep.sum()),always=int(firstonly.sum()),middle=int(mid.sum()),
           distinct_middle=int(ids.sum()),same_as_gate=int((overlap&keep).sum()),
           outside_gates=int((~overlap&keep).sum()),outside_gates_middle=int((~overlap&ids).sum())))
    write('distinct',out,verify)


def run(verify):
    install()
    stamp=cr.check()
    meta=load(red.BUNDLE/'accepted.json')
    require(meta['spec']==red.spec(stamp),'panels')
    bank=masks.read(stamp)
    manifest=csv_rows(OUT/'masks.csv')
    records=csv_rows(OUT/'directions.csv')
    inputs=csv_rows(OUT/'signals.csv')
    n=len(KEYS)
    counts=np.zeros((3,n,2,NR,NRULE),np.int32)
    original=np.zeros((len(NAMES),NR,NRULE),bool)
    witnesses=[]
    cells=[]
    full_states=[]
    clock=time.time()
    controls=np.zeros((2,len(REF)),np.int64)
    hist=np.zeros((2,25),np.int64)
    fail=np.zeros((2,27),np.int64)
    for k,key in enumerate(KEYS):
        f=red.read(key,meta)
        i,j=divmod(k,len(cm.NAMES))
        body=state_pairs(key,manifest[k],bank,f)
        full_states.append(body)
        controls+=f['control']
        hist+=f['histogram']
        fail+=f['failed']
        require(f['gated'].shape==original[i].shape,'gated dimension')
        if not j:
            original[i]=f['gated']
        require(np.array_equal(original[i],f['gated']),'unchanged H endpoints')
        counts[:,k]=np.stack([f[u] for u in TYPES])
        active=int(manifest[k]['trigger'])
        ids,used=red.support(k,bank)
        for y,side in enumerate(SIDE):
            up=used[y]
            item=dict(key=key,gate=NAMES[i],side=side,triggered=active,**inputs[j],axis=len(up),
                     interior=int(((up>0)&(up<active)).sum()),
                     middle=int(((20*up>=active)&(20*(active-up)>=active)).sum()))
            for t in WITNESS:
                witnesses.append(dict(**item,arm=records[t]['arm'],low=PAIRS[t][0],high=PAIRS[t][1],
                                **compact(counts[:,k,y,t])))
            cells.append(dict(**item,**compact(counts[:,k,y].sum(1))))
        if k%100==0:
            print(k,len(body),round(time.time()-clock,1),flush=True)
    require(np.array_equal(counts[0].sum((0,1,2)),meta['total'])and
            np.array_equal(counts[1].sum((0,1,2)),meta['central']),'all states')
    hosts=[]
    for i,gate in enumerate(NAMES):
        for j in np.flatnonzero(original[i,:,0]):
            hosts.append(dict(gate=gate,row=j,arm=records[j]['arm'],low=PAIRS[j][0],high=PAIRS[j][1],
                **{name:int(v) for name,v in zip(PANEL,original[i,j],strict=True)}))
    write('gated',hosts,verify)
    write('all_gates',[dict(gate=gate,**dict(zip(PANEL,original[i].sum(0),strict=True)))
                       for i,gate in enumerate(NAMES)],verify)
    write('cells',cells,verify)
    write('lambda',witnesses,verify)
    byroute=[]
    for y,side in enumerate(SIDE):
        for i,rec in enumerate(records):
            byroute.append(dict(**rec,side=side,**compact(counts[:,:,y,i].sum(1))))
    write('directions',byroute,verify)
    membership=defaultdict(list)
    for q,entry in enumerate(cells):
        for field in ('gate','code','field'):
            membership[field,entry[field]].append(q)
        membership['ratio',str(entry['top'])+'/'+str(entry['denominator'])].append(q)
        membership['all','all'].append(q)
    sizes=np.asarray([c['axis']for c in cells])
    arr=counts.reshape(3,2*n,NR,NRULE)
    out=[]
    for (study,name),indices in membership.items():
        for mode in ('both',*SIDE):
            idx=np.asarray([x for x in indices if mode=='both' or SIDE[x%2]==mode])
            for stat in line_summary(arr[:,idx],[cells[e]['gate']for e in idx]):
                out.append(dict(axis=study,level=name,side=mode,possible=int(sizes[idx].sum())*NR,**stat))
    write('summary',out,verify)
    categories=[d+'_'+cat for d in (V,M)for cat in hf.load_products(d,hf.ARMS)[0]]
    details=[]
    for k,labels,matrix in (('control',REF,controls),('wins',range(25),hist),
                            ('failed_omit',categories,fail)):
        for i,u in enumerate(labels):
            details.append(dict(key=k,item=u,concentrated=matrix[0,i],diffuse=matrix[1,i],total=matrix[:,i].sum()))
    write('histograms',details,verify)
    pack=np.concatenate(full_states)
    require(len(pack)==meta['total'][RAW],'all raw assignments')
    del full_states,counts,arr
    unique(pack,bank,meta,verify)
    require(cr.check()==stamp,'sweep stamp')


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--verify',action='store_true')
    run(a.parse_args().verify)
