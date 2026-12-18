"""Sum pairwise wins, normalize only after pooling over the same predeclared window."""
from collections import defaultdict
from itertools import product
import argparse
import numpy as np
from common6 import csv_rows, DS, hashfile, load, require, run_dir
from analysis6 import keyed, checked_csv
from analyze import check, install, tag, OUT, LINE, KINDS, GROUPS, PAIRS, NAMES, EPS, EFFECTS, ORDER, OUTCOMES, p


def read(ds,stamp,tabs):
    folder=run_dir(tag(ds))
    r=load(folder/'accepted.json')
    require(r['run']==folder.name and r['ds']==ds and r['stamp']==stamp and
            all(hashfile(folder/(k+'.csv'))==v['sha256'] for k,v in r['outputs'].items()) and
            all(hashfile(run_dir(k)/'accepted.json')==v for k,v in r['dependencies'].items()),'wrong diagnostic')
    tabs['receipts'].append(dict(dataset=ds,run=folder.name,stamp=stamp,accepted=hashfile(folder/'accepted.json'),
        diagnostics=r['outputs'].get('diagnostics',{}).get('sha256','')))
    checks=csv_rows(folder/'checks.csv')
    cats=[r['category'] for r in checks if int(r['changed'])]
    tabs['checks'].extend(checks)
    if cats:
        counts=csv_rows(folder/'counts.csv')
        data=csv_rows(folder/'diagnostics.csv')
        tabs['counts'].extend(counts)
        require(len(counts)==132*2*len(cats) and len(data)==8*len(counts),'incomplete rows')
        for cat in cats:
            values=[r for r in data if r['category']==cat]
            yield cat,keyed(values,'signal','t','kind','mode')


def scale(entries,kind):
    # Each row contributes one condition. Columns in the two modes stay paired.
    out={}
    for m in ('U','G'):
        data=[entries[u,str(t),kind,m] for u in p.SIGNALS for t in p.T]
        numeric=list(data[0])[8:]
        out[m]={k:np.array([float(v[k]) for v in data]) for k in numeric}
    out['diff']={k:out['G'][k]-out['U'][k] for k in numeric}
    return out


def add_effects(tabs,data,meta,mask,metric):
    row=dict(**meta,metric=metric)
    for m,s in data.items():
        z={k[len(metric)+1:]:v[mask] for k,v in s.items() if k.startswith(metric+'_')}
        for key,value in z.items():
            row[m+'_'+key]=value.mean()
        for k in ('native_product','native_binary','native_subtype','native_observed','mean_within'):
            row[m+'_gt_'+k]=int((z[k]>EPS).sum())
            row[m+'_lt_'+k]=int((z[k]< -EPS).sum())
        for order in ORDER:
            total=sum(z[order+'_'+label] for label in EFFECTS)
            require(np.allclose(total,z['native_observed']-z['random_product'],atol=EPS,rtol=0),'effect residual')
    tabs['decomposition'].append(row)


def add_pairs(tabs,data,meta,mask):
    for i,name in enumerate(NAMES):
        for cell in PAIRS:
            row=dict(**meta,condition=name,cell=cell)
            key=name+'_'+cell
            require(np.all(np.abs(data['diff']['mass_'+key])<EPS),'mass mismatch')
            mass=data['U']['mass_'+key][mask].mean()
            row['mass']=mass
            for m,s in data.items():
                v=s['win_'+key][mask].mean()
                row[m+'_wins']=v
                row[m+'_rate']=v/mass if mass else None
                if i:
                    before=s['win_'+NAMES[i-1]+'_'+cell][mask].mean()
                    row[m+'_increment']=v-before
            tabs['pairs'].append(row)


def publish(verify):
    install()
    stamp=check()
    tables=defaultdict(list)
    idx=list(product(p.SIGNALS,p.T))
    for ds in DS:
        for cat,group in read(ds,stamp,tables):
            for k in KINDS:
                data=scale(group,k)
                for w in ('center','full'):
                    mask=np.array([w=='full' or 1.<=t<=3. for u,t in idx])
                    n=int(mask.sum())
                    require(n==(120 if w=='center' else 264),'window')
                    meta=dict(dataset=ds,category=cat,window=w,points=n,kind=k)
                    for metric in OUTCOMES:
                        add_effects(tables,data,meta,mask,metric)
                    add_pairs(tables,data,meta,mask)
                for t in p.T:
                    row=dict(dataset=ds,category=cat,t=t,kind=k)
                    ix=np.array([t==value for u,value in idx])
                    for metric in OUTCOMES:
                        for e in ('random_product','native_observed',*('mean_'+s for s in EFFECTS)):
                            q=metric+'_'+e
                            row[q]=data['diff'][q][ix].mean()
                    tables['thresholds'].append(row)
    for window,k,m in product(('center','full'),KINDS,OUTCOMES):
        for ds in DS:
            eligible=[r for r in tables['decomposition'] if
                      (r['dataset'],r['window'],r['kind'],r['metric'])==(ds,window,k,m)]
            n=sum(r['dataset']==ds for r in tables['checks'])
            require(len(eligible)==dict(VisA=2,MVTec=7,KSDD2=0)[ds],'product coverage')
            row=dict(dataset=ds,window=window,kind=k,metric=m)
            for effect in ('random_product','native_observed',*('mean_'+s for s in EFFECTS)):
                row[effect]=sum(r['diff_'+effect] for r in eligible)/(n if m=='auroc' else 1)
            tables['pooled'].append(row)
    require(len(tables['checks'])==28 and len(tables['pairs'])==1152 and len(tables['counts'])==2376,
            'coverage')
    for name,rows in tables.items():
        print(name,checked_csv(OUT/(name+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    publish(a.parse_args().verify)
