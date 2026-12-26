"""Trusted post-seal GT scoring in original coordinates. No image feedback to operators."""
from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

from .provenance import ROOT, ARMS, BASE, digest, sha, checked, read, write, new_id, capture, t0, elapsed
from .catalog import catalog, invariants, suite, timing_suite
from .dispatch import STAGES, META, gate, active, TIMING_GPU
from .validate import threshold, plans
from .prepare import data, identities
from .pixels import sealed_predictions
from .windows import AREAS, PRIMARY, greedy, grid, random_pairs, uniform


def components(mask):
    """8-connectivity, bounding rectangle and maximum inscribed pixel-center diameter."""
    if not mask.any():
        return []
    labels,n=ndimage.label(mask,structure=np.ones((3,3),bool))
    result=[]
    h,w=mask.shape
    for i,(ys,xs) in enumerate(ndimage.find_objects(labels),1):
        part=labels[ys,xs]==i
        padded=np.pad(part,1)
        width=xs.stop-xs.start
        height=ys.stop-ys.start
        info=dict(component=i,pixels=int(part.sum()),left=xs.start,top=ys.start,right=xs.stop,bottom=ys.stop,
                  short=min(width,height),edge=int(xs.start==0 or ys.start==0 or xs.stop==w or ys.stop==h),
                  thickness=float(2*ndimage.distance_transform_edt(padded).max()-1))
        table=np.pad(part,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
        result.append((info,table))
    assert n==len(result) and sum(t['pixels'] for t,_ in result)==int(mask.sum())
    return result


def counts(region,x,y,s):
    info,z=region
    l=np.clip(x-info['left'],0,z.shape[1]-1)
    r=np.clip(x+s-info['left'],0,z.shape[1]-1)
    t=np.clip(y-info['top'],0,z.shape[0]-1)
    b=np.clip(y+s-info['top'],0,z.shape[0]-1)
    return z[b,r]-z[t,r]-z[b,l]+z[t,l]


def controls(uid,w,h,regions,areas):
    for area,hot in areas:
        x,y,s,_=grid(w,h,area)
        pixels=sum((counts(g,x,y,s) for g in regions),start=np.zeros_like(x))
        loc=greedy(uid,w,h,area,pixels,1)[:5]
        yield 'gt',area,loc,-1
        yield 'uniform',area,uniform(w,h,area),-1
        for seed,loc in enumerate(random_pairs(w,h,area),42):
            yield 'random',area,loc,seed


def visible_metrics(regions,locations):
    n=len(locations)
    if not regions:
        return {k:np.full(n,np.nan) for k in ('coverage','miss','region_miss','first','weighted','covered_pixels')},None,None
    x1,y1,x2,y2,s=np.asarray(locations,dtype=np.int64).T
    first=np.stack([counts(r,x1,y1,s) for r in regions],axis=1)
    total=first+np.stack([counts(r,x2,y2,s) for r in regions],axis=1)
    denom=np.array([meta['pixels'] for meta,_ in regions])
    assert (total<=denom).all() and (total>=first).all() and (first>=0).all()
    return dict(coverage=(2*total>=denom).mean(1),miss=(total.max(1)==0).astype(float),
                region_miss=(total==0).mean(1),first=(2*first>=denom).mean(1),
                weighted=total.sum(1)/denom.sum(),covered_pixels=total.sum(1)),total,first


def image_info(row,uid,regs,kind_by_group):
    return dict(uid=uid,db=row['dataset'],category=row['category'],group=row['group'],
                light='C1' if row['dataset']=='real' else row['lighting'],
                kind='tiny' if row['tiny'] else ('other' if row['label'] else 'normal'),
                stratum=kind_by_group[row['group']],pixels=row['mask_pixels'],regions=len(regs))


def registration_fields(reg,w,h,ew,eh,regions):
    left,top,right,bottom=reg['overlap_xyxy']
    # Each GT pixel center is assigned to its containing pixel in the effective view.
    exposed=0
    for info,_ in regions:
        exposed+=int((2*info['left']+1)*ew<2*left*w or (2*info['right']-1)*ew>=2*right*w or
                     (2*info['top']+1)*eh<2*top*h or (2*info['bottom']-1)*eh>=2*bottom*h)
    return dict(**{k:v for k,v in reg.items() if k!='overlap_xyxy'},exposed_regions=exposed,
                exposed_image=bool(exposed),overlap_fraction=(right-left)*(bottom-top)/(ew*eh))


def get_source(rows,cfg,stage,cat,jobs):
    raw=defaultdict(list)
    diag=defaultdict(dict)
    pixel=[]
    thresholds=[]
    for job in jobs:
        folder=active(job)
        c,a,r=job['cat'],job['arm'],job['ref']
        assert c==cat
        req,preds=sealed_predictions(folder)
        panel=read(folder/'pixel.json')
        assert panel['seal']==sha(folder/'seal.json')
        ncal=len(req['support'])
        cal=preds[:ncal]
        query=preds[ncal:]
        assert not set(d['uid'] for d in cal) & set(d['uid'] for d in query)
        assert [v['uid'] for v in query]==cfg['queries']
        assert [v['uid'] for v in cal]==cfg['cal']
        assert sum(rows[q['uid']]['mask_pixels'] for q in query)==panel['positive']
        spec=dict(db=cfg['db'],category=c,arm=a,ref=r)
        cuts={}
        for m in job['methods']:
            pixel.append(dict(**spec,method=m,ap=panel['ap'][m],pixels=panel['pixels'],
                              positive=panel['positive'],images=panel['n'],task=job['task']))
            cut=cuts[m]=threshold([q['scores'][m] for q in cal])
            thresholds.append(dict(**spec,method=m,threshold=cut,n=ncal,
                                   order=(95*(ncal+1)+99)//100,uid_list=digest(cfg['cal'])))
        for q in query:
            u=q['uid']
            assert rows[u]['category']==cat
            for name,value in q['meta'].items():
                if name=='R06':
                    continue
                key=(a,r,name)
                if name=='Q15':
                    value={k:v for k,v in value.items() if v['rarest_band'] is not None}
                    prior=diag[u].setdefault(key,{})
                    for k,v in value.items():
                        assert prior.setdefault(k,v)==v
                elif key in diag[u]:
                    assert diag[u][key]==value,(a,r,name,u)
                else:
                    diag[u][key]=value
            for m,rec in q['methods'].items():
                for area,k,x,y,x2,y2,s,v1,v2,t1,t2 in rec['windows']:
                    # Additional hotspot fractions were sealed with the primary maps
                    # for reuse. Open these sensitivity panels only at full development.
                    if (stage!='P2b' and k!=10) or (stage=='P3' and area!=10):
                        continue
                    cut=cuts[m]
                    raw[u].append((a,m,r,area,k/10,x,y,x2,y2,s,v1,v2,t1,t2,rec['score'],cut,
                                   None if cut is None else int(rec['score']>cut),int(rec['empty']),-1))
            for m,rec in q['channels'].items():
                if 'counts' in rec:
                    diag[u][a,r,m]=rec['counts']
                else:
                    (area,k,x,y,x2,y2,s,v1,v2,t1,t2),=rec['windows']
                    raw[u].append((a,m,r,area,k/10,x,y,x2,y2,s,v1,v2,t1,t2,rec['score'],None,None,int(rec['empty']),-2))
    return raw,diag,pixel,thresholds


def score_class(args):
    stage,cat,cfg,jobs,tmp=args
    rows=identities()
    raw,diag,pixel,thresholds=get_source(rows,cfg,stage,cat,jobs)
    infos=[]
    images=[]
    regions=[]
    details=[]
    random_draws=[]
    registrations=[]
    channels=[]
    periodic=[]
    q15=[]
    kinds={}
    for uid in cfg['queries']:
        row=rows[uid]
        kind='normal' if not row['label'] else 'tiny' if row['tiny'] else 'other'
        rank=('normal','tiny','other')
        kinds[row['group']]=max(kinds.get(row['group'],'normal'),kind,key=rank.index)
    cols=['arm','method','ref','area','hot','x1','y1','x2','y2','side','window1','window2',
          'ties1','ties2','score','threshold','opened','empty','seed']
    keys=['arm','method','ref','area','hot']
    probabilities=['coverage','miss','region_miss','first','weighted','covered_pixels']
    dims=read(META/'inputs.json')['shapes'][f"{cfg['width']}x{cfg['height']}"]
    for uid in cfg['queries']:
        row=rows[uid]
        w,h=row['width'],row['height']
        assert set(raw)==set(cfg['queries'])
        mask=data.load_mask(row)
        gt=components(mask)
        info=image_info(row,uid,gt,kinds)
        infos.append(info)
        for meta,_ in gt:
            details.append(dict(uid=uid,**meta))
        if not gt:
            assert not row['label']
        for (a,r,name),record in diag[uid].items():
            x=dict(uid=uid,arm=a,ref=r)
            if name=='registration':
                fields=registration_fields(record,w,h,dims[a]['effective_width'],dims[a]['effective_height'],gt)
                registrations.append(dict(**x,**fields,regions=len(gt)))
            if name=='Q15':
                for width,s in record.items():
                    q15.append(dict(**x,width=int(width),**s))
            if name=='Q20':
                d=dict(**x,**record)
                for key in ('Q20_neighbors','Q20_rot90_neighbors'):
                    if (a,r,key) in diag[uid]:
                        d.update({key+f'_{i}':int(n) for i,n in enumerate(diag[uid][a,r,key])})
                periodic.append(d)
        records=raw[uid]
        for m,area,loc,seed in controls(uid,w,h,gt,PRIMARY if stage=='P3' else AREAS):
            for a in ARMS:
                records.append((a,m,'main',area,1.,*loc,None,None,None,None,None,None,None,None,seed))
        base=pd.DataFrame.from_records(records,columns=cols)
        base['uid']=uid
        base['actual']=2*base['side'].pow(2)/(w*h)
        outcomes,covered,first=visible_metrics(gt,base[['x1','y1','x2','y2','side']].to_numpy())
        for k,val in outcomes.items():
            base[k]=val
        channel=base.seed.eq(-2)
        if channel.any():
            channels.append(base.loc[channel])
        random=base.seed.ge(42)
        random_draws.append(base.loc[random])
        keep=~(channel|random)
        rnd=base.loc[random].groupby(keys,as_index=False)[[*probabilities,'actual']].mean()
        rnd['uid']=uid
        images.extend([base.loc[keep].drop(columns='seed'),rnd])
        if gt:
            # Store per-ROI numerators before weighting. Collapse random draws only
            # inside the same image, arm, area and connected component.
            take=np.flatnonzero(~channel)
            src=base.loc[~channel,[*keys,'uid']].reset_index(drop=True)
            rand=src.method.eq('random')
            for j,(meta,_) in enumerate(gt):
                block=src.copy()
                block['component']=meta['component']
                block['pixels']=meta['pixels']
                block['covered']=covered[take,j]
                block['first_covered']=first[take,j]
                block['ratio']=block.covered/meta['pixels']
                block['ge50']=(2*block.covered>=meta['pixels']).astype(float)
                block['untouched']=(block.covered==0).astype(float)
                block['draws']=1
                average=block[rand].groupby([*keys,'uid','component','pixels'],as_index=False).mean(numeric_only=True)
                average['draws']=20
                regions.extend([block[~rand],average])
    figs=dict(roi=pd.DataFrame(details),roster=pd.DataFrame(infos),pixel=pd.DataFrame(pixel),
              thresholds=pd.DataFrame(thresholds),registration=pd.DataFrame(registrations),
              q15=pd.DataFrame(q15),period=pd.DataFrame(periodic))
    for name,items in [('images',images),('regions',regions),('channels',channels),('random',random_draws)]:
        figs[name]=pd.concat(items,ignore_index=True) if items else pd.DataFrame()
    for name,frame in figs.items():
        frame.to_pickle(tmp/(cat+'-'+name+'.pkl'))
    print(cat,'images',len(figs['images']),'regions',len(figs['regions']),'GT components',len(details),flush=True)
    return list(figs)


def merge(stage,out,workers):
    from tempfile import TemporaryDirectory
    verified=read(STAGES/stage/'quality-verified.json')
    assert verified['protocol']==digest(invariants())
    config=read(META/'inputs.json')
    scope=config['stages'][stage]
    jobs=list(plans(stage,'quality'))
    assert {j['task']:sha(ROOT/'tasks'/j['task']/'accepted.json') for j in jobs}==verified['tasks']
    with TemporaryDirectory(dir=ROOT/'tmp') as tmpdir:
        tmp=Path(tmpdir)
        groups=[(stage,c,scope[c],[j for j in jobs if j['cat']==c],tmp) for c in scope]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fields=list(pool.map(score_class,groups))
        assert all(f==fields[0] for f in fields)
        for name in fields[0]:
            table=pd.concat([pd.read_pickle(tmp/(c+'-'+name+'.pkl')) for c in scope],ignore_index=True)
            if name=='roster':
                assert set(table['uid'])=={u for c in scope.values() for u in c['queries']}
                assert table.uid.is_unique
                roster=table
            if name=='images':
                table=table.merge(roster,on='uid',how='left',validate='many_to_one')
                assert not table.duplicated(['uid','arm','method','ref','area','hot']).any()
                assert table.loc[table.kind.ne('normal'),'coverage'].notna().all()
                assert table.loc[table.kind.eq('normal'),'coverage'].isna().all()
                assert table.loc[table.method.str.match('^[QR]'),'threshold'].notna().all()
            if name=='regions':
                assert not table.duplicated(['uid','component','arm','method','ref','area','hot']).any()
                assert table.ratio.between(0,1).all()
            if name in ('images','regions','channels','random'):
                table.to_pickle(out/(name+'.pkl'))
            else:
                table.to_csv(out/(name+'.csv'),index=False)
    write(out/'catalog.json',catalog())


def timing(stage,out):
    lock=gate(stage)
    cfg=read(META/'inputs.json')['stages'][stage]
    thresholds=read(STAGES/stage/'thresholds.json')
    x=pd.read_pickle(out/'images.pkl')
    selected=x[(x.ref=='main') & (x.area==10) & (x.hot==1)]
    columns=['uid','arm','method','x1','y1','x2','y2','side','opened','score','window1','window2']
    expected={(r.uid,r.arm,r.method):r for r in selected[columns].itertuples(index=False)}
    rows=[]
    refs=[]
    observed=set()
    physical={}
    for job in plans(stage,'timer'):
        path=active(job)
        req=job['request']
        timer=read(path/'timer.json')
        done=read(path/'done.json')
        assert req['protocol']==digest(invariants())
        cat,a=job['cat'],job['arm']
        assert timer['request']==digest(req)
        family=req['methods'][0][0]
        assert set(req['methods'])=={m for m in timing_suite(stage,a,lock) if m[0]==family}
        assert done['gpu']==TIMING_GPU[a+family]
        assert physical.setdefault(a+family,done['uuid'])==done['uuid']
        assert [k['uid'] for k in req['queries']]==cfg[cat]['timed']
        fp=checked(path/'measurements.jsonl',timer['measurements'])
        common=dict(db=cfg[cat]['db'],category=cat,arm=a,ref='main',gpu=done['gpu'],uuid=done['uuid'],
                    platform='gpu41/RTX3090/FP32/'+done['uuid'],task=job['task'])
        for m,meta in timer['metadata'].items():
            assert len(meta['warmup_ms'])==5
            refs.append(dict(**common,method=m,first_ms=meta['first']['ms'],warm_mean_ms=np.mean(meta['warmup_ms']),
                             precompute_ms=meta['reference'].get('ms',0),gpu_bytes=meta['reference'].get('cuda_bytes',0),
                             host_bytes=meta['reference'].get('host_rgb_bytes',0)))
        for line in fp.read_bytes().splitlines():
            rec=json.loads(line)
            u,m=rec['uid'],rec['method']
            b=expected[u,a,m]
            assert req['thresholds'][m]==thresholds[cat][a][m]
            assert rec['repeat'] in range(4) and u in cfg[cat]['timed']
            assert (u,a,m,rec['repeat']) not in observed
            observed.add((u,a,m,rec['repeat']))
            (window,)=rec['windows']
            if window[:7]!=[10,10,b.x1,b.y1,b.x2,b.y2,b.side] or rec['score']!=b.score or rec['opened']!=b.opened or window[7:9]!=[b.window1,b.window2]:
                raise ValueError(f'quality/timing disagreement {(u,a,m,b,rec)}')
            rows.append(dict(**common,**{k:v for k,v in rec.items() if k!='windows'}))
    wanted={(u,a,m,r) for c in cfg.values() for u in c['timed'] for a in ARMS for m in timing_suite(stage,a,lock) for r in range(4)}
    assert wanted==observed
    print(stage,'matched quality/timing records',len(observed),flush=True)
    pd.DataFrame(rows).to_csv(out/'timing.csv',index=False)
    pd.DataFrame(refs).to_csv(out/'reference-cost.csv',index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['P2a','P2b','P3'])
    p.add_argument('phase',choices=['join','time'])
    p.add_argument('--workers',type=int,default=7)
    args=p.parse_args()
    stage=args.stage
    clock=t0()
    gate(stage)
    attempt=new_id()
    target=STAGES/stage/'scored'
    target.mkdir(exist_ok=True)
    snap=capture(attempt)
    print(attempt,stage,args.phase,flush=True)
    if args.phase=='join':
        merge(stage,target,args.workers)
    else:
        prior=read(target/'score.json')
        for f,fp in prior['files'].items():
            checked(target/f,fp)
        timing(stage,target)
    files={f.name:sha(f) for f in target.iterdir() if f.is_file() and f.name!='score.json'}
    rec=dict(stage=stage,attempt=attempt,phase=args.phase,cmd=sys.argv,files=files,
             inputs=digest(read(META/'inputs.json')),protocol=digest(invariants()),
             source=snap,time=elapsed(clock),gpu_hours=0)
    write(STAGES/stage/(attempt+'.json'),rec)
    write(target/'score.json',rec)
    print(stage,args.phase,rec['time'],flush=True)


if __name__=='__main__':
    main()
