"""Publish direct W, matched controls, Bm, adversarial envelopes and KSDD2 within-stratum evidence."""
from argparse import ArgumentParser
import numpy as np
import rp_sample as replay
from rp_sample import (ROOT,OUT,HERE,DS,V,M,K,REF,p,s,hf,pr,install,R,checked_csv,source,
          require,run_name,load,digest,hashfile,run_dir,TOL,columns,keyset)
from pr_stats import rule
from hf_decompose import am
from rp_data import co
from common6 import cohort
from route_statistics import METRICS,RAW,REPS

TRAITS=(*co.DESCRIPTION,*co.RANKS)
PANELS=ROOT/'replay'
SPECIAL=('AP192','L','U','Bm','best24','best21')
HOST=tuple(i for i,k in enumerate(REF)if k not in ('DINO192','PC_MAP_1','PC_MAP_5'))


def save(dest,name,records,verify):
    if records:
        meta=checked_csv(dest/(name+'.csv'),records,verify)
        require(meta['bytes']<4900000,'split '+name)
        print(name,len(records),flush=True)


def receive(phase,d,stamp,rows):
    base,names=columns(rows)
    root=run_dir(source(phase,d))
    rec=load(root/'accepted.json')
    require(rec['stamp']==stamp and rec['columns']==list(names)and rec['run']==root.name and
            rec['config']==hashfile(root/'config.json')and rec['archive']==hashfile(root/'values.npz'),'raw scores')
    v,t,cats=s.rs.read_draws(run_name(phase,d),d,names,stamp,[source(phase,d)])
    with np.load(root/'values.npz',allow_pickle=False)as f:
        data={k:f[k]for k in f.files}
    require(cats==rec['products'] and np.array_equal(data['products'],np.stack([t[k]for k in RAW],1)),
            'product origins')
    u=cohort(d,'test')[1]
    require(keyset(u)==rec['test'],'query')
    product=np.asarray([cats.index(r['category'])for r in u])
    y=data['labels']
    alarm=data['test']>data['cuts'][product]
    require(np.array_equal(alarm[y==1].sum(0),v['micro_tp'][0])and
            np.array_equal(alarm[y==0].sum(0),v['fp'][0]),'alerts')
    return names,cats,v,data,alarm,product


def compare(d,point,ref):
    differences={k:point[k]-ref[k]for k in METRICS}
    mask=rule(d,differences)
    return differences,mask


def study(phase,d,stamp,rows,verify):
    names,cats,v,data,alarm,product=receive(phase,d,stamp,rows)
    dest=OUT/'recheck'/phase/d
    q=data['quality']
    save(dest,'quality',[dict(arm=key,**dict(zip(TRAITS,y,strict=True)))
             for key,y in zip(names,q,strict=True)],verify)
    save(dest,'products',[dict(category=cat,arm=key,threshold=data['cuts'][k,i],
         **dict(zip(RAW,data['products'][k,:,i],strict=True)))
             for k,cat in enumerate(cats)for i,key in enumerate(names)],verify)
    bounds={}
    for name,ids in (('best24',range(24)),('best21',HOST)):
        bounds[name]={key:(j[:,ids].min(1)if key=='fp'else j[:,ids].max(1))for key,j in v.items()}
    comparisons=[]
    changes=[]
    margins=[]
    summary=[]
    omission=[]
    preferences=[]
    effects=[]
    y=data['labels']
    for i,row in enumerate(rows):
        a=row['case']
        w=names.index(a)
        point={k:z[:,w]for k,z in v.items()}
        high=data['test_gate'][i]
        both=np.ones(REPS+1,bool)
        same=np.ones(REPS+1,bool)
        stats=dict(case=a,full=row['full'],pass_here=int(data['full'][i]),
           n_cal=data['cal_gate'].shape[1],high_cal=data['cal_gate'][i].sum(),n=len(y),
           high=high.sum(),high_normal=high[y==0].sum(),high_micro=high[y==1].sum(),
           high_other=high[y==2].sum(),**dict(zip(TRAITS,q[w],strict=True)))
        for name,target in [*((t,t)for t in REF),('L',row['low']),('U',row['high']),('Bm',row['bm']),
                            ('best24','best24'),('best21','best21')]:
            if not target:
                continue
            origin=bounds.get(target)
            if origin is None:
                idx=names.index(target)
                origin={k:z[:,idx]for k,z in v.items()}
            delta,mask=compare(d,point,origin)
            n=int(mask[1:,0].sum())
            if name in REF:
                both&=mask[:,0]
                if REF.index(name)in HOST:
                    same&=mask[:,0]
            elif name in bounds:
                require(np.array_equal(mask[:,0],both if name=='best24'else same),'joint mask')
            if name in SPECIAL:
                stats[name]=n/REPS
                stats[name+'_point']=int(mask[0,0])
            comparisons.append(dict(case=a,against=name,target=target,point=int(mask[0,0]),
                   draws=n,frac=n/REPS,strict=int(mask[1:,1].sum()),tolerated=int(mask[1:,2].sum())))
            if name not in SPECIAL:
                continue
            for k,z in delta.items():
                lo,hi=np.quantile(z[1:],[.025,.975])
                ok=z<=0 if k=='fp'else z>=-TOL if k=='auroc'else z>0
                margins.append(dict(case=a,against=name,metric=k,observed=z[0],low=lo,high=hi,
                      positive=(z[1:]>0).sum(),zero=(z[1:]==0).sum(),pass_rate=ok[1:].mean()))
            if name in bounds:
                continue
            for j,group in enumerate(('normal','micro','other')):
                take=y==j
                l=alarm[take,w]
                r=alarm[take,idx]
                role=high[take]
                changes.append(dict(case=a,against=name,group=group,n=len(l),both=int((l&r).sum()),
                    neither=int((~l&~r).sum()),gain=int((l&~r).sum()),loss=int((~l&r).sum()),
                    high_gain=int((l&~r&role).sum()),high_loss=int((~l&r&role).sum())))
        if d==K:
            left,right=[data['test'][:,names.index(row[s])]for s in ('low','high')]
            pref=am._preference(y,left,right,high)
            rev=am._preference(y,right,left,high)
            require(np.allclose(pref['omit'],-rev['omit'],rtol=0,atol=TOL,equal_nan=True),'reverse preference')
            effects.append(pref)
            for mode,res in enumerate(('raw','rounded')):
                for turn,side in enumerate(('low','high')):
                    for m,key in enumerate(('ap','auroc')):
                        idx=mode,turn,m
                        z=pref['preference'][idx]
                        x=pref['omit_extrema'][idx]
                        loc=pref['omit_extrema_index'][idx]
                        require(np.isfinite(z)and np.isfinite(x).all(),'finite group')
                        preferences.append(dict(case=a,reading=res,side=side,metric=key,preferred=z,
                                   min_after_drop=x[0],worst_row=loc[0],max_after_drop=x[1],best_row=loc[1]))
            for j,stage in enumerate(('agree','high_ap','all_drops')):
                stats[stage]=int(pref['stage'][j])
        else:
            for j,cat in enumerate(cats):
                t,u,z=data['omissions'][i,j]
                omission.append(dict(case=a,omit=cat,micro=t,fp_margin=u,auroc=z,
                               retained=int(t>0 and u>=0 and z>=-TOL)))
        summary.append(stats)
    if d==K:
        archive=p.compress(PANELS/phase/'ksdd2.npz',{k:np.stack([f[k]for f in effects])for k in effects[0]},verify)
        s.rs.fixed(PANELS/phase/'accepted.json',dict(source=hashfile(__file__),phase=phase,stamp=stamp,
           method=hashfile(am.__file__),archive=archive),verify)
    for name,records in [('summary',summary),('paired',margins),('retention',comparisons),
               ('alerts',changes),('omissions',omission),('preference',preferences)]:
        save(dest,name,records,verify)
    return summary


def main(phase,verify):
    install()
    stamp,rows,_=replay.register(phase,'check')
    arrays={d:study(phase,d,stamp,rows,verify)for d in DS}
    overview=[]
    for i,r in enumerate(rows):
        require(int(all(arrays[d][i]['pass_here']for d in DS))==r['full'],'intersection')
        item=dict(r)
        for d,keys in [(V,('micro_tp','fp','auc','micro05')),(M,('micro_tp','fp','auc','micro05')),
                       (K,('micro_tp','ap','rounded_ap','agree','high_ap','all_drops'))]:
            block=arrays[d][i]
            item.update({d+'_'+k:block.get(k,'')for k in (*keys,*SPECIAL)})
        overview.append(item)
    save(OUT/'recheck'/phase,'overview',overview,verify)
    require(stamp==replay.register(phase,'check')[0],'case drift')


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('phase',choices=replay.PHASES)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    main(a.phase,a.verify)
