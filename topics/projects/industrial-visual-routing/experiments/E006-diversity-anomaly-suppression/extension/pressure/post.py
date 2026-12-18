"""P22. Pairwise uncertainty, product omissions and threshold sensitivity of all finite labels."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from point import DS,VM,REF,META,lib,job,EPS,OUT,R,install,checked_csv,require,hashfile,run_dir,load,TOL,write,chunks

K=job.rs.METRICS
ORIENT=('micro_tp','fp','auroc')
PANEL=('P4__CT4153','P4__CT4411','P9b__EL3181','P9b__EL4007','P9b__EL4012',
       'P18__PX2221','P18d__VT0310','P20__SW0134','P20__SW0692','P20__SW0888','P20__SW0902',
       'P20__SW1097','P3__Z4_post_three_1_0_above','P20__SW2022')


def rows(base,name):
    return [v for file in sorted(base.glob(name+'_[0-9][0-9].csv')) for v in lib.csv_rows(file)]


def criteria(d,z,ref):
    return job.strict(d,*(z[k] for k in (*ORIENT,'ap')),ref)


def omit(d,z,detail,ref):
    require(d in VM,'single product')
    mask=[]
    for j in range(detail['micro_tp'].shape[0]):
        part={k:z[k]-detail[k][j] for k in ('micro_tp','fp')}
        part.update({k:np.delete(detail[k],j,axis=0).mean(0) for k in ('auroc','ap')})
        mask.append(criteria(d,part,ref))
    return np.stack(mask)


def report(d,verify):
    stamp=job.check()
    lab=lib.labels()
    keys,aux,m,raw,cats=job.read(d,stamp,lab)
    keep=np.array([i for i,a in enumerate(keys) if a not in lib.BENCH],int)
    ref=np.array([keys.index(a) for a in REF])
    z={k:x[0] for k,x in m.items()}
    before=rows(OUT/d,'quality')
    orig=rows(OUT,'comparison')
    require([r['arm'] for r in before]==[r['arm'] for r in orig]==list(keys),'order')
    for k in ('micro_tp','fp','tp','auroc','ap'):
        require(np.max(abs(z[k]-[float(r[k]) for r in before]))<1.e-12,'grid points')
    bands=[]
    conf={}
    results=[]
    for k in K:
        a,b=job.bound(m[k],keep,ref,k)
        half=float(np.quantile(a,.95))
        lim=float(np.quantile(b,1-.05/7))
        conf[k]=(half,lim)
        bands.append(dict(dataset=d,metric=k,comparisons=len(keep)*len(ref),reps=job.rs.REPS,
                          radius=half,directional=lim,primary=int(k in (('ap',) if d=='KSDD2' else ORIENT))))
    write(OUT/d,'bands',bands,verify)
    references=tuple(dict.fromkeys((*REF,'D','AnomalyDINO672','ST','AN')))
    focus=set(PANEL)|{r['arm'] for r in orig if int(r['wins'])>=22 or int(r['previous'])}
    focus|={r['arm'] for r in rows(OUT,'frontier') if r['group']=='expanded'}
    for a in sorted(focus):
        i=keys.index(a)
        for name in references:
            j=keys.index(name)
            for k,x in m.items():
                diff=x[:,i]-x[:,j]
                lo,hi=np.quantile(diff[1:],[.025,.975])
                rad=conf[k][0] if name in REF else None
                results.append(dict(dataset=d,arm=a,control=name,metric=k,delta=diff[0],low=lo,high=hi,
                    simultaneous_low=diff[0]-rad if rad is not None else None,
                    simultaneous_high=diff[0]+rad if rad is not None else None))
    write(OUT/d,'focus',results,verify)
    products=[]
    for i,c in enumerate(cats):
        for a in sorted(focus|set(references)):
            j=keys.index(a)
            products.append(dict(dataset=d,category=c,arm=a,cut=aux['cuts'][i,j],
               **{k:v[i,j] for k,v in raw.items()}))
    write(OUT/d,'focus_products',products,verify)
    robust=[]
    data=[dict(index=i,arm=a,micro_at_05=z['micro_at_05'][i]) for i,a in enumerate(keys)]
    for target,names in META.items():
        idx=np.array([keys.index(a) for a in names])
        same=criteria(d,z,idx)
        expected=np.array([all(r['mask'][REF.index(a)]=='1' for a in names) for r in before])
        require(np.array_equal(same,expected),'exact comparator screen drift')
        con=np.ones(len(keys),bool)
        for k in (('ap',) if d=='KSDD2' else ORIENT):
            gap=(z[k]-z[k][idx].max()) if k!='fp' else (z[k][idx].min()-z[k])
            lower=gap-conf[k][1]
            accepted=lower>0 if k in ('ap','micro_tp') else lower>=0
            con&=accepted
            robust.append(dict(dataset=d,control=target,component=k,passed=int(accepted[keep].sum()),
                               count=len(keep),largest_lower=lower[keep].max(),bound=conf[k][1]))
        if d in VM:
            flags=omit(d,z,raw,idx)
            removed=flags.sum(0)
            equal=z['micro_at_05']>z['micro_at_05'][idx].max()
            for i,v in enumerate(data):
                v[target+'_omit']=int(removed[i])
                v[target+'_equal']=int(equal[i])
                v[target+'_cert']=int(con[i])
        else:
            for i,v in enumerate(data):
                v[target+'_cert']=int(con[i])
    write(OUT/d,'directions',robust,verify)
    chunks(OUT/d,'check',data,verify,15000)
    receipt=[]
    for tag in (job.raw_name(d),job.draw_name(d),*lib.sources(d)):
        path=run_dir(tag)
        receipt.append(dict(dataset=d,run=tag,directory=path.name,path=(path/'accepted.json').relative_to(R),
            sha256=hashfile(path/'accepted.json')))
    for g in lib.FAMILIES:
        path=lib.source(d,g)
        receipt.append(dict(dataset=d,run='estimates_'+g,directory=path.name,
            path=(path/'accepted.json').relative_to(R),sha256=hashfile(path/'accepted.json')))
    write(OUT/d,'sources',receipt,verify)
    print('reported',d,len(focus),len(results),flush=True)


def aggregate(verify):
    check={d:rows(OUT/d,'check') for d in DS}
    orig=rows(OUT,'comparison')
    keys=[r['arm'] for r in orig]
    require(all([r['arm'] for r in v]==keys for v in check.values()),'joint order')
    candidates=[i for i,k in enumerate(keys) if k not in lib.BENCH]
    results=[]
    for target in META:
        for group in ['all']+list(dict.fromkeys(orig[i]['family'] for i in candidates)):
            pos=[i for i in candidates if group=='all' or orig[i]['family']==group]
            winner=[i for i in pos if int(orig[i][target])]
            subset=[i for i in winner if all(int(check[d][i][target+'_omit'])==n for d,n in zip(VM,[12,15],strict=True))]
            eps=[i for i in winner if int(orig[i][target+'_sync'])]
            eq=[i for i in winner if all(int(check[d][i][target+'_equal']) for d in VM)]
            cert=[i for i in pos if all(int(check[d][i][target+'_cert']) for d in DS)]
            robust=set(subset).intersection(eps,eq)
            require(set(cert)<=set(winner),'directional screen contradiction')
            row=dict(group=group,control=target,labels=len(pos),passing=len(winner),both_omit=len(subset),
                both_sync=len(eps),both_equal=len(eq),all_checks=len(robust),
                distinct_all_checks=len({orig[i]['first'] for i in robust}),directional=len(cert))
            results.append(row)
            if group=='all':
                print(row,flush=True)
    write(OUT,'stability',results,verify)
    for k in ('bands','directions','sources'):
        write(OUT,k,[v for d in DS for v in lib.csv_rows(OUT/d/(k+'.csv'))],verify)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('target',choices=('combine',*DS))
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    if args.target=='combine':
        aggregate(args.verify)
    else:
        report(args.target,args.verify)
