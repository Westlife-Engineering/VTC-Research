"""One post hoc contrast over nine completed, compatible single-readout studies."""
from collections import defaultdict
from pathlib import Path
from itertools import product
import argparse
import os
import sys

import numpy as np
from common6 import ALL,DS,R,hashfile,keyset,cohort,require,load,run_dir
from analysis6 import checked_csv
from statistics6 import read_calibration
from verification.archived import install

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'elastic')]
import replay_elastic
import route_statistics as rs

FAMILIES=('localref','model','elastic','match','moment','channel','equal','proxy','vote')
CONTROLS=('V','AN16','AP192','SETS_VLM','ADORE_SINGLE','ADORE_RANK',
          'MMR_A_FIRST','MMR_A_NORM','KEEP_GRID','DINO192','PC_MAP_1','PC_MAP_5')
EL=('EL3181','EL3349','EL3397','EL4006','EL4007','EL4012')
FOCUS=EL+('PX2221','EL1339','MT1902','MT1564','TR1176','VT0310')
COLS=CONTROLS+FOCUS
EPS=(-1.e-6,0.,1.e-6)
N=len(CONTROLS)
K=rs.METRICS


def source(f,ds):
    name=f+'-assess-'+ds
    folder=run_dir(name)
    r=load(folder/'accepted.json')['config']
    keys=tuple(r['parents'])
    arms=tuple(r['arms'])
    count=(len(arms)-len(ALL))//3
    active=arms[len(ALL):len(ALL)+count]
    require(arms==ALL+active+tuple('ONLY_'+a for a in active)+tuple('REM_'+a for a in active)
            and r['seed']==42 and r['repetitions']==2000 and len(keys)==2,'unexpected survey block')
    for phase,key in zip(('cal','test'),keys,strict=True):
        rec=load(run_dir(key)/'accepted.json')
        require(rec['phase']==phase and rec['dataset']==ds and rec['order']==keyset(cohort(ds,phase)[1])
                and rec['stamp']==r['stamp'] and tuple(rec['arms'])==arms,'incompatible score parent')
    data=rs.read_draws(name,ds,arms,r['stamp'],keys)
    return name,keys,arms,active,data


def groups(ds):
    """Load exact signed bootstrap draws and compare every repeated control."""
    by={}
    ids=[]
    sources=[]
    bounds={}
    rows=[]
    for f in FAMILIES:
        name,keys,arms,active,(draws,parts,categories)=source(f,ds)
        if not by:
            by={a:{k:draws[k][:,arms.index(a)].copy() for k in K} for a in CONTROLS}
            bounds={k:[np.full(2000,np.inf),np.full(2000,-np.inf)] for k in K}
        c=np.arange(len(ALL),len(ALL)+len(active))
        for k in K:
            block=draws[k]
            require(np.isfinite(block).all() and all(
                np.max(np.abs(block[:,arms.index(a)]-by[a][k]))<1.e-12 for a in CONTROLS),
                'unaligned bootstrap draws')
            for start in range(0,len(c),512):
                v=block[:,c[start:start+512]]
                e=v[1:]-v[0]
                bounds[k][0]=np.minimum(bounds[k][0],e.min(1))
                bounds[k][1]=np.maximum(bounds[k][1],e.max(1))
        for a in active:
            if a in FOCUS:
                by[a]={k:draws[k][:,arms.index(a)].copy() for k in K}
        ids.extend(active)
        rows.extend(dict(dataset=ds,arm=a,family=f,**{k:draws[k][0,i] for k in K})
                    for i,a in enumerate(active,len(ALL)))
        for kind,tag in zip(('draws','cal','test'),(name,*keys),strict=True):
            folder=run_dir(tag)
            sources.append(dict(dataset=ds,family=f,role=kind,columns=len(active),
                name=tag,run=folder.name,sha256=hashfile(folder/'accepted.json')))
        del draws,parts
        print(ds,f,len(active),flush=True)
    require(len(set(ids))==len(ids) and set(by)==set(COLS),'unaccounted candidates')
    radius=[]
    for k,(low,high) in bounds.items():
        x=np.stack([by[a][k] for a in CONTROLS],axis=1)
        e=x[1:]-x[0]
        largest=np.maximum(high-e.min(1),e.max(1)-low)
        rad=float(np.quantile(largest,.95,method='linear'))
        radius.append(dict(dataset=ds,metric=k,routes=len(ids),references=N,pairs=len(ids)*N,
                           draws=len(largest),radius=rad))
    return rows,by,radius,sources


def intervals(ds,by,radius):
    for a,b in product(FOCUS,CONTROLS):
        for r in radius:
            k=r['metric']
            values=by[a][k]-by[b][k]
            low,high=np.quantile(values[1:],[.025,.975],method='linear')
            rad=r['radius']
            yield dict(dataset=ds,arm=a,reference=b,metric=k,delta=values[0],low=low,high=high,
                       joint_low=values[0]-rad,joint_high=values[0]+rad,
                       resamples_positive=int((values[1:]>0).sum()),resamples_tied=int((values[1:]==0).sum()),
                       resamples_negative=int((values[1:]<0).sum()))


def stress(ds,by):
    """Check operating points under independently perturbed score cuts and omitted products."""
    candidates={}
    for f in FAMILIES:
        name=f+'-assess-'+ds
        cfg=load(run_dir(name)/'accepted.json')['config']
        arms=tuple(cfg['arms'])
        chosen=[a for a in COLS if a in arms and a not in candidates]
        if not chosen:
            continue
        ca,te=map(run_dir,cfg['parents'])
        rec=load(te/'accepted.json')
        require(hashfile(ca/'cuts.json')==rec['cuts'] and hashfile(te/'scores.npy')==rec['scores'],
                'score or cutoff drift')
        cuts=read_calibration(ca/'cuts.json')
        q=cohort(ds,'test')[1]
        x=np.load(te/'scores.npy',mmap_mode='r',allow_pickle=False)
        per=rs.read(name,'by_product',cfg['stamp'])
        scores={(r['arm'],r['category']):float(r['auroc']) for r in per if r['arm'] in chosen}
        cats=sorted(cuts.cuts)
        require(tuple(cuts.arm_ids)==arms and tuple(rec['arms'])==arms,'different signed columns')
        for a in chosen:
            candidates[a]=(x[:,arms.index(a)].copy(),np.asarray([cuts.cuts[t['category']][a] for t in q]),
                           np.asarray([scores[a,c] for c in cats]))
    micro=np.array([bool(t.get('micro')) for t in q])
    neg=np.array([not t['gold'] for t in q])
    cat=np.array([t['category'] for t in q])
    def stats(a):
        x,cut,auc=candidates[a]
        full=np.stack([x>cut+t for t in EPS])
        mt=full[:,micro].sum(1)
        fp=full[:,neg].sum(1)
        tp=full[:,~neg].sum(1)
        require(mt[1]==by[a]['micro_tp'][0] and fp[1]==by[a]['fp'][0] and tp[1]==by[a]['tp'][0]
                and abs(auc.mean()-by[a]['auroc'][0])<1.e-12,'incorrect working point')
        return mt,fp,tp,auc,full[1]
    all_values={a:stats(a) for a in COLS}
    for a in FOCUS:
        m,f,_,u,v=all_values[a]
        for b in CONTROLS:
            bm,bf,_,bu,bv=all_values[b]
            signs=(m[:,None]>bm)&(f[:,None]<=bf)&(u.mean()>=bu.mean()-1.e-14)
            omit=[]
            if len(cats)>1:
                for j,c in enumerate(cats):
                    ok=cat!=c
                    omit.append(int(v[ok&micro].sum()>bv[ok&micro].sum()
                           and v[ok&neg].sum()<=bv[ok&neg].sum()
                           and np.delete(u,j).mean()>=np.delete(bu,j).mean()-1.e-14))
            yield dict(dataset=ds,arm=a,reference=b,strict=int(signs[1,1]),
                       eps_pass=int(signs.sum()),omit_pass=sum(omit),omit_n=len(omit),
                       micro_gain=int((micro&v&~bv).sum()),micro_loss=int((micro&~v&bv).sum()),
                       added_false=int((neg&v&~bv).sum()),removed_false=int((neg&~v&bv).sum()),
                       true_gain=int((~neg&v&~bv).sum()),true_loss=int((~neg&~v&bv).sum()),
                       all_alarms_same=int((v==bv).sum()),test=len(q))


def passes(x,refs,ds):
    if ds=='KSDD2':
        return sum(x['ap']>r['ap'] for r in refs)
    return sum(x['micro_tp']>r['micro_tp'] and x['fp']<=r['fp'] and x['auroc']>=r['auroc']-1.e-14
               for r in refs)


def main(verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    install()
    tables=defaultdict(list)
    record={}
    for ds in DS:
        rows,by,radius,sources=groups(ds)
        tables['intervals'].extend(intervals(ds,by,radius))
        tables['stress'].extend(stress(ds,by))
        tables['radii'].extend(radius)
        tables['sources'].extend(sources)
        refs=[{k:v[0] for k,v in by[a].items()} for a in CONTROLS]
        for a,cols in by.items():
            tables['comparison'].append(dict(dataset=ds,arm=a,role='reference' if a in CONTROLS else 'route',
                     **{k:v[0] for k,v in cols.items()},wins=passes({k:v[0] for k,v in cols.items()},refs,ds)))
        for r in rows:
            item=record.setdefault(r['arm'],dict(arm=r['arm'],family=r['family']))
            require(item['family']==r['family'],'duplicate route')
            item[ds]=passes(r,refs,ds)
    for a,row in record.items():
        row['all']=int(all(row[d]==N for d in DS))
        tables['counts'].append(row)
    print('cross',[row['arm'] for row in record.values() if row['all']],flush=True)
    require({a for a,r in record.items() if r['all']}==set(EL),'verify cross-study frontier')
    for k,rows in tables.items():
        print(k,checked_csv(OUT/(k+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
