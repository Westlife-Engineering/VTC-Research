"""P29c. Same-draw baseline comparisons over the full union of the declared frontiers."""
from argparse import ArgumentParser
import numpy as np
import tf_replay as tr
import cp_stats as cp
from tf_replay import (DS,V,M,K,REF,RAW,REPS,METRICS,ROOT,OUT,HERE,fp,s,install,require,
       run_dir,load,hashfile,tag,source)

DEST=ROOT/'summaries'
READER=('tf_stats.py','test_tf_stats.py','../concentration/cp_stats.py','../route_statistics.py')
TRAITS=tr.tri.freq.QUALITY
LABELS=('micro','fp','auc')


def rivals(d,v):
    n=v['ap'].shape[1]
    keys=('ap',)if d==K else ('micro_tp','fp','auroc')
    result=np.zeros((n,24),np.int32)
    total=np.zeros(n,np.int32)
    for b in range(0,n,256):
        r=slice(b,b+256)
        allwin=True
        for j,_ in enumerate(REF):
            win=cp.advantage(d,{k:v[k][1:,r]-v[k][1:,j:j+1]for k in keys})
            result[r,j]=win.sum(0)
            allwin=win if j==0 else allwin&win
        total[r]=allwin.sum(0)
    return result,total


def checked(d,stamp):
    folder=run_dir(source(d))
    rec=load(folder/'accepted.json')
    names=tuple(rec['columns'])
    require(rec['stamp']==stamp and names[:24]==REF and len(names)==len(set(names))
          and hashfile(folder/'readout.npz')==rec['archive'],'readout '+d)
    with np.load(folder/'readout.npz',allow_pickle=False)as f:
        x={k:f[k]for k in ('products','quality','slots','omissions','raw','full')}
    draws,cats=tr.validated(d,names,stamp,x)
    aux=cp.basic(d,names,draws)
    each,total=rivals(d,draws)
    require(np.array_equal(aux['point'],x['raw']) and np.array_equal(aux['best24'],total) and
       np.array_equal(aux['AP192'],each[:,REF.index('AP192')]),'same draws')
    return names,x,cats,aux,each


def report(d,stamp,rows,verified,tables):
    names,x,cats,aux,each=checked(d,stamp)
    count=len(names)
    slots=x['slots']
    require(slots.shape==(len(rows),)and x['full'][slots].all(),'row alignment')
    entries=[]
    for j,arm in enumerate(names):
        rec=dict(arm=arm,**dict(zip(TRAITS,x['quality'][j],strict=True)),
              **{k:int(v[j])for k,v in aux.items()})
        if d!=K:
            for q,label in enumerate(LABELS):
                v=x['omissions'][j,:,q]
                rec['min_'+label]=v.min()
                rec['omit_'+label]='|'.join(cats[u]for u in np.flatnonzero(v==v.min()))
        for k,b in enumerate(REF):
            rec['beats_'+b]=int(each[j,k])
        entries.append(rec)
    fp.save('paired/'+d,entries,verified,tables)
    print('reported',d,count,len(slots),flush=True)
    return [entries[i]for i in slots],cats,x


def ranking(rate,idx):
    require(len(idx)>0,'frontiers')
    lo=rate.min(1)
    top=int(lo[idx].max())
    ties=idx[lo[idx]==top]
    i=ties[0]
    return dict(minimum_best=top,minimum_median=float(np.median(lo[idx])),
           minimum_mean=float(lo[idx].mean()),above45=int((lo[idx]>.45*REPS).sum()),
           at_least_half=int((lo[idx]>=REPS/2).sum()),above_half=int((lo[idx]>REPS/2).sum()),
           ties=len(ties),**{d+'_best':int(rate[idx,j].max())for j,d in enumerate(DS)},
           **{d+'_at_first':int(rate[i,j])for j,d in enumerate(DS)}),ties


def groups(rows):
    bits=np.array([int(r['membership'])for r in rows],dtype=np.uint32)
    yield 'union','both',np.arange(len(rows))
    for j,(group,kind)in enumerate(fp.LEVELS):
        yield group,kind,np.flatnonzero((bits>>j)&1)


def run(verified):
    install()
    _,stamp=tr.open_design()
    proof=fp.check()
    rows=fp.table('selections',proof['design']['tables'])
    sources={k:hashfile(run_dir(k)/'accepted.json')for d in DS for k in (source(d),tag(d))}
    tables={}
    panels={d:report(d,stamp,rows,verified,tables)for d in DS}
    summary=[]
    for i,r in enumerate(rows):
        chosen={d:panels[d][0][i]for d in DS}
        rec={k:r[k]for k in ('case','cell','trial','side','low','upper','other','state','t','radius',
                              'actions','membership','control','single_factor','drop_both','full_all','over_W2B','route')}
        for d,obj in chosen.items():
            keys=['arm','micro_tp','fp','auc','ap','best24','AP192','best21']
            if d!=K:
                keys.extend(['only_fp','pass_fp','pass_micro','pass_auc','min_micro','min_fp','min_auc'])
            for k in keys:
                rec[d+'_'+k]=obj[k]
        for key in ('best24','best21','AP192'):
            rec['min_'+key]=min(obj[key]for obj in chosen.values())
        rec['weakest']='|'.join(d for d,item in chosen.items()if item['best24']==rec['min_best24'])
        summary.append(rec)
    fp.save('combined',summary,verified,tables,chunk=3500)
    rates={k:np.array([[r[d+'_'+k]for d in DS]for r in summary])for k in ('best24','best21','AP192')}
    by_front=[]
    winners=[]
    for group,kind,idx in groups(rows):
        for key,b in rates.items():
            stat,ties=ranking(b,idx)
            by_front.append(dict(group=group,kind=kind,opponent=key,labels=len(idx),
                assignments=len({rows[i]['route']for i in idx}),first=rows[ties[0]]['case'],
                tied_assignments=len({rows[i]['route']for i in ties}),**stat))
            winners.extend(dict(group=group,kind=kind,opponent=key,case=rows[i]['case'])for i in ties)
    fp.save('comparison',by_front,verified,tables)
    fp.save('ties',winners,verified,tables)
    detail=[]
    for d in (V,M):
        items,cats,x=panels[d]
        for i in np.flatnonzero(rates['best24'].min(1)==rates['best24'].min(1).max()):
            col=x['slots'][i]
            require(int(rows[i]['case'][2:])==i+1,'catalog order')
            for h,name in enumerate(cats):
                detail.append(dict(case=rows[i]['case'],dataset=d,product=name,
                  **dict(zip(RAW,x['products'][h,:,col],strict=True)),
                  **dict(zip(('remaining_'+k for k in LABELS),x['omissions'][col,h],strict=True))))
    fp.save('leader_omissions',detail,verified,tables)
    doc=dict(scripts={k:hashfile(HERE/k)for k in READER},sources=sources,stamp=stamp,
        profile=proof['stamp'],tables=tables,order=list(REF),metrics=list(METRICS),draws=REPS)
    require(tr.open_design()[1]==stamp and sources=={k:hashfile(run_dir(k)/'accepted.json')for k in sources},
        'consistency')
    DEST.mkdir(exist_ok=True,parents=True)
    s.rs.fixed(DEST/'accepted.json',doc,verified)
    print('accepted',verified,by_front[0],flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    run(cli.parse_args().verify)
