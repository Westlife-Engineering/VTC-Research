"""P29. Summarize complete paired outcomes, fixed cutoffs, direct answer movements and omissions."""
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np

import tri_replay as tr
import cp_stats as cp
from tri_replay import (s,p,source,tag,DS,V,M,K,check,data,ROLES,STEPS,ROOT,REF,run_dir,
          hashfile,TOL,RAW,REPS,METRICS,load,checked_csv,require,install,keyset,ORDER,NAMES)
from common6 import cohort

TRAITS=tr.freq.QUALITY
FLAGS=tr.freq.FLAGS
CHANNELS=(*REF,*ROLES[1:],'best21','best24')
COMPARE=('AP192',*ROLES[1:],'best24')
TRANSITIONS=('both','neither','entered','exited','entered_changed','exited_changed',
             'G_cut_entry','G_cut_exit','W_cut_entry','W_cut_exit')


def folder(stage):
    return ROOT/('paired-'+stage)


def save(stage,d,key,rows,verified,log,chunk=8000):
    if not rows:
        return
    for a in range(0,len(rows),chunk):
        label=key if len(rows)<=chunk else key+f'-{1+a//chunk:03}'
        k=(d+'/' if d else '')+label+'.csv'
        log[k]=checked_csv(tr.tables(stage)/k,rows[a:a+chunk],verified)


def receive(stage,d,stamp,names):
    base,meta=tr.check_sources(stage,d,stamp,names)
    v,r,cats=s.rs.read_draws(tag(stage,d),d,names,stamp,[source(stage,d)])
    with np.load(base/'readout.npz',allow_pickle=False)as f:
        values={k:f[k]for k in f.files if k!='cal'}
    test=cohort(d,'test')[1]
    require(cats==meta['products'] and keyset(test)==meta['test'] and
           np.array_equal(values['products'],np.stack([r[k]for k in RAW],axis=1)), 'paired origins')
    prod=np.asarray([cats.index(r['category'])for r in test])
    values['threshold']=values['cuts'][prod]
    values['alarm']=values['test']>values['threshold']
    y=values['labels']
    require(all(np.array_equal(v[k][0],values['alarm'][m].sum(0)) for k,m in
        [('micro_tp',y==1),('fp',y==0),('tp',y>0)]),'original events')
    with np.load(tr.path(stage)/'paths.npz',allow_pickle=False)as f:
        left,right=np.r_[0,f['stops']][ORDER.index(('test',d)):ORDER.index(('test',d))+2]
        values['route']=f['instructions'][:,left:right]
        values['side']=f['branches'][:,left:right]
    require(values['route'].shape==values['test'].T.shape,'routes')
    return v,cats,values,prod


def compare(d,v,ix,x,n):
    diffs=('point','low','high','mean','positive','negative')
    metrics=np.zeros((n,len(COMPARE),len(METRICS),len(diffs)))
    masks=np.zeros((n,len(CHANNELS),REPS+1),bool)
    moves=np.zeros((n,len(COMPARE)-1,3,len(TRANSITIONS)),np.int32)
    ready=np.ones((n,len(CHANNELS)),bool)
    columns={'best21':cp.envelope(v,cp.HOST),'best24':cp.envelope(v,range(24))}
    for i,target in enumerate(CHANNELS):
        refs=ix.get(target,np.full(n,REF.index(target) if target in REF else -1))
        if target not in columns:
            ready[:,i]=refs>=0
        cases=np.flatnonzero(ready[:,i])
        for a in range(0,len(cases),96):
            batch=cases[a:a+96]
            w,b=ix['W'][batch],refs[batch]
            delta={k:v[k][:,w]-(columns[target][k]if target in columns else v[k][:,b]) for k in METRICS}
            wins=cp.advantage(d,delta)
            if d==K and target in ROLES:
                wins[0]=delta['ap'][0]>TOL
            masks[batch,i]=wins.T
            if target not in COMPARE:
                continue
            j=COMPARE.index(target)
            for h,k in enumerate(METRICS):
                z=delta[k][1:]
                lo,hi=np.quantile(z,[.025,.975],axis=0)
                metrics[batch,j,h]=np.column_stack((delta[k][0],lo,hi,z.mean(0),
                                                    (z>0).sum(0),(z<0).sum(0)))
            if target=='best24':
                continue
            old=x['alarm'][:,b].T
            new=x['alarm'][:,w].T
            held_old=(x['test'][:,w]>x['threshold'][:,b]).T
            held_new=(x['test'][:,b]>x['threshold'][:,w]).T
            # Bm is a score shift over L. Treat a change in applied shift as an intervention too.
            changed=(x['route'][w]!=x['route'][b])if target!='Bm'else (x['test'][:,w]!=x['test'][:,b]).T
            inc=new&~old
            dec=old&~new
            checks=(new&old,~new&~old,inc,dec,inc&changed,dec&changed,
                    held_old&~old,old&~held_old,new&~held_new,held_new&~new)
            for m in range(3):
                good=x['labels']==m
                moves[batch,j,m]=np.column_stack([r[:,good].sum(1)for r in checks])
                require(np.all(moves[batch,j,m,:4].sum(1)==good.sum()),'transition cells')
    return (dict(differences=metrics,alarms=moves,beats=np.packbits(masks,axis=2,bitorder='little'),valid=ready),
            masks,diffs)


def one(stage,d,stamp,items,verified,log):
    rows,cols,names,ix=items
    v,cats,x,prod=receive(stage,d,stamp,names)
    aux=cp.basic(d,names,v)
    require(np.array_equal(x['raw'],aux['point']),'rank comparison against controls')
    arrays,indicator,diffs=compare(d,v,ix,x,len(rows))
    q=ix['W']
    require(np.array_equal(indicator[:,-1,1:].sum(1),aux['best24'][q])and
            np.array_equal(indicator[:,:len(REF)].all(1),indicator[:,-1]),'same draw and comparator')
    signature=p.compress(folder(stage)/(d+'.npz'),arrays,verified)
    products,quality,summary,intervals,movements,omits=[],[],[],[],[],[]
    for j,arm in enumerate(names):
        quality.append(dict(arm=arm,**dict(zip(TRAITS,x['quality'][j],strict=True)),
               **{k:int(x[k][j])for k in FLAGS},**{k:int(v0[j])for k,v0 in aux.items()if k!='point'}))
    for i,row in enumerate(rows):
        col=q[i]
        cid=row['case']
        profile=dict(case=cid,**quality[col])
        for z,target in enumerate(CHANNELS):
            if not arrays['valid'][i,z]:
                continue
            hit=indicator[i,z,1:]
            profile['wins_'+target]=int(hit.sum())
            if target in ROLES:
                profile['over_'+target]=int(indicator[i,z,0])
            if target in COMPARE:
                j=COMPARE.index(target)
                direct=arrays['differences'][i,j]
                intervals.append(dict(case=cid,target=target,passed=int(hit.sum()),observed=int(indicator[i,z,0]),
                    **{k+'_'+f:y for k,t in zip(METRICS,direct,strict=True)
                         for f,y in zip(diffs[:4],t[:4],strict=True)}))
                if target!='best24':
                    for h,label in enumerate(('normal','micro','other')):
                        movements.append(dict(case=cid,against=target,label=label,
                              **dict(zip(TRANSITIONS,arrays['alarms'][i,j,h],strict=True))))
        if d!=K:
            drop=x['omissions'][col]
            for j,key in enumerate(('micro','fp','auc')):
                profile['min_'+key]=drop[:,j].min()
            for label,(micro,fp,auc)in zip(cats,drop,strict=True):
                omits.append(dict(case=cid,removed=label,micro=micro,fp_margin=fp,auc=auc,
                                   ok=int(micro>0 and fp>=0 and auc>=-TOL)))
        summary.append(profile)
        for j,key in enumerate(cats):
            status=dict(case=cid,category=key,threshold=x['cuts'][j,col],
                  **dict(zip(RAW,x['products'][j,:,col],strict=True)))
            for h,label in enumerate(('normal','micro','other')):
                a=(prod==j)&(x['labels']==h)
                for v0,sigil in enumerate(('L','U','B')):
                    use=a&(x['side'][i]==v0)
                    status[label+'_'+sigil]=int(use.sum())
                    status[label+'_'+sigil+'_alarms']=int(x['alarm'][use,col].sum())
            products.append(status)
    for name,table in [('quality',quality),('summary',summary),('alerts',movements),
                       ('paired',intervals),('omissions',omits),('products',products)]:
        save(stage,d,name,table,verified,log,4000)
    rec=dict(dataset=d,arrays=signature,labels=list(diffs),source=hashfile(run_dir(source(stage,d))/'accepted.json'),
          paired=hashfile(run_dir(tag(stage,d))/'accepted.json'))
    print('checked',d,len(quality),len(summary),len(movements),flush=True)
    return rec,summary,quality,x


def run_all(stage,verified):
    stamp=check(stage)
    items=data(stage)
    rows,cols,names,ix=items
    log={}
    parts={d:one(stage,d,stamp,items,verified,log)for d in DS}
    tr.reconcile(items,{d:r[3]for d,r in parts.items()})
    output=[]
    for i,row in enumerate(rows):
        q=dict(row)
        for k,index in ix.items():
            for flag in ('raw','full'):
                q[k+'_'+flag]=''if index[i]<0 else int(all(parts[d][2][index[i]][flag]for d in DS))
            if k!='W':
                q['beat_'+k]=''if index[i]<0 else int(all(parts[d][1][i]['over_'+k]for d in DS))
        for d,(_,summ,_,_)in parts.items():
            x=summ[i]
            keys=('micro_tp','fp','tp','auc','ap','micro05','AP192','best24',
                  'wins_GU','wins_GB','wins_W2','wins_W2B','wins_Bm')
            q.update({d+'_'+k:x.get(k,'') for k in keys})
            if d!=K:
                q.update({d+'_'+k:x[k]for k in ('min_micro','min_fp','min_auc','only_fp')})
        q['all_four']=int(bool(int(q['full_all']))and q['beat_W2B'])
        q['all_four_drop']=q['all_four']*int(q['drop_both'])
        q['smallest24']=min(q[d+'_best24']for d in DS)
        q['every_majority']=int(q['smallest24']>REPS//2)
        require(q['W_raw']==int(row['raw'])and q['W_full']==int(row['spare_iso_omit'])and
          all(q['beat_'+k]==int(row['over_'+key])for k,key in zip(('GU','GB','W2'),('U','B','W2'),strict=True)),
          'base decisions')
        output.append(q)
    save(stage,'','overview',output,verified,log)
    rec=dict(stamp=stamp,script=hashfile(__file__),basic=hashfile(cp.__file__),cases=len(rows),columns=len(names),
           input={d:a[0]for d,a in parts.items()},tables=log,channels=list(CHANNELS),contrasts=list(COMPARE),
           fields=list(METRICS),transitions=list(TRANSITIONS),repetitions=REPS)
    s.rs.fixed(folder(stage)/'accepted.json',rec,verified)
    print('accepted',stage,verified,len(rows),sum(r['all_four']for r in output),max(r['smallest24']for r in output))


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('stage',choices=STEPS)
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    install()
    run_all(args.stage,args.verify)
