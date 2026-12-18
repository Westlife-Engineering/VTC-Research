"""P28. Signed calibration replay, paired outcomes and group-wise route transitions."""
from argparse import ArgumentParser
from collections import defaultdict
import time
import numpy as np
from common6 import cohort
from cp_replay import (s,source,tag,DS,V,M,K,check,data,LOC,PARTS,ROOT,REF,co,p,run_dir,hashfile,
                       TOL,RAW,REPS,METRICS,load,checked_csv,require,install,keyset,masks,BANK)

FAMILY=(*co.DESCRIPTION,*co.RANKS)
FLAGS=('raw','stable','spare','iso','omit','full')
QUESTIONS=(('W','raw','raw'),('W','full','full'),('G','raw','base24'),('G','full','base_full'))
RW=ROOT/'paired'
HOST=[i for i,k in enumerate(REF) if k not in ('DINO192','PC_MAP_1','PC_MAP_5')]
N=96


def receive(d,stamp,names):
    base=run_dir(source(d))
    rec=load(base/'accepted.json')
    require(rec['run']==base.name and rec['config']==hashfile(base/'config.json')and rec['stamp']==stamp
           and rec['columns']==list(names)and rec['archive']==hashfile(base/'readout.npz'),'source')
    v,t,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    q=cohort(d,'test')[1]
    require(keyset(q)==rec['test']and cats==rec['products'],'image order')
    with np.load(base/'readout.npz',allow_pickle=False)as f:
        values={k:f[k] for k in f.files if k!='cal'}
    require(np.array_equal(values['products'],np.stack([t[k]for k in RAW],1)),'products')
    product=np.array([cats.index(k['category'])for k in q])
    threshold=values['cuts'][product]
    labels=values['labels']
    flags=values['test']>threshold
    require(np.array_equal(v['micro_tp'][0],flags[labels==1].sum(0)) and
            np.array_equal(v['fp'][0],flags[labels==0].sum(0)) and
            np.array_equal(v['tp'][0],flags[labels>0].sum(0)),'original counts')
    with np.load(BANK/'mask.npz',allow_pickle=False)as f:
        bounds=np.r_[0,f['stops']]
        first,stop=bounds[masks.ORDER.index(('test',d)):masks.ORDER.index(('test',d))+2]
        high=f['selected'][:,first:stop]
    require(high.shape[1]==len(q),'selected')
    return v,cats,values,product,flags,high


def advantage(d,delta):
    if d==K:
        return delta['ap']>0
    return (delta['micro_tp']>0)&(delta['fp']<=0)&(delta['auroc']>=-1.e-14)


def envelope(v,take):
    return {k:(np.min if k=='fp'else np.max)(z[:,take],1,keepdims=True)for k,z in v.items()}


def basic(d,names,v):
    reference=envelope(v,range(24))
    host=envelope(v,HOST)
    result=defaultdict(list)
    keys=['ap'] if d==K else ['micro_tp','fp','auroc']
    for a in range(0,len(names),N):
        block=slice(a,a+N)
        def diff(ctrl):
            return {k:v[k][:,block]-ctrl[k] for k in keys}
        delta=diff(reference)
        win=advantage(d,delta)
        result['point'].append(win[0])
        result['best24'].append(win[1:].sum(0))
        result['best21'].append(advantage(d,diff(host))[1:].sum(0))
        result['AP192'].append(advantage(d,diff({k:v[k][:,[REF.index('AP192')]]for k in keys}))[1:].sum(0))
        if d!=K:
            k=delta['micro_tp'][1:]>0
            f=delta['fp'][1:]<=0
            u=delta['auroc'][1:]>=-1.e-14
            for label,z in [('pass_micro',k),('pass_fp',f),('pass_auc',u),('only_fp',k&~f&u)]:
                result[label].append(z.sum(0))
    return {k:np.concatenate(u) for k,u in result.items()}


def against(d,cases,names,ix,v,alarm,high,y):
    channels=(*REF,*PARTS[1:],'best24')
    keys=['ap'] if d==K else ['micro_tp','fp','auroc']
    baseline=envelope(v,range(24))
    n=len(cases)
    # counts for every comparator, intervals and alerts for the pre-specified contrasts.
    contrast=('AP192',*PARTS[1:],'best24')
    trials=np.empty((n,len(channels),2),np.int32)
    stats=np.empty((n,len(contrast),len(METRICS),5))
    gain=np.empty((n,len(contrast)-1,3,6),np.int32)
    for j,name in enumerate(channels):
        b=None if name=='best24'else ix[name]if name in PARTS else np.full(n,REF.index(name))
        for a in range(0,n,N):
            block=slice(a,a+N)
            w=ix['W'][block]
            diff={k:v[k][:,w]-(baseline[k]if b is None else v[k][:,b[block]])for k in
                  (METRICS if name in contrast else keys)}
            ok=advantage(d,diff)
            trials[block,j,0]=ok[0]
            trials[block,j,1]=ok[1:].sum(0)
            if name not in contrast:
                continue
            idx=contrast.index(name)
            for k,key in enumerate(METRICS):
                z=diff[key]
                r=z[1:]
                lo,hi=np.quantile(r,[.025,.975],axis=0)
                stats[block,idx,k]=np.stack((z[0],lo,hi,(r>0).sum(0),(r==0).sum(0)),1)
            if b is None:
                continue
            u=alarm[:,w].T
            t=alarm[:,b[block]].T
            h=high[block]
            group=(u&t,~u&~t,u&~t,~u&t,u&~t&h,~u&t&h)
            for label in (0,1,2):
                gain[block,idx,label]=np.stack([m[:,y==label].sum(1)for m in group],1)
                require((gain[block,idx,label,:4].sum(1)==(y==label).sum()).all(),'alert totals')
    return dict(compared=trials,stats=stats,alerts=gain),channels,contrast


def publish(d,stamp,items,verify):
    start=time.time()
    cases,cols,names,ix=items
    v,cats,x,product,alarm,high=receive(d,stamp,names)
    aux=basic(d,names,v)
    require(np.array_equal(aux['point'],x['raw']),'point comparator')
    q=x['quality']
    comparison,channels,contrast=against(d,cases,names,ix,v,alarm,high,x['labels'])
    w=ix['W']
    require(np.array_equal(comparison['compared'][:,-1,1],aux['best24'][w]),'matched 24')
    archive=p.compress(RW/(d+'.npz'),comparison,verify)
    store={}
    def output(key,rows):
        store[key]=checked_csv(LOC/d/(key+'.csv'),rows,verify)
        require(store[key]['bytes']<4900000,'split table '+key)
    quality=[]
    for j,name in enumerate(names):
        quality.append(dict(arm=name,**dict(zip(FAMILY,q[j],strict=True)),
                   **{k:int(x[k][j])for k in FLAGS},**{k:int(val[j])for k,val in aux.items() if k!='point'}))
    output('quality',quality)
    differences=[]
    movements=[]
    omissions=[]
    stratified=[]
    summary=[]
    for i,row in enumerate(cases):
        task=row['case']
        col=w[i]
        z=dict(case=task,arm=names[col],**{k:int(x[k][col])for k in FLAGS},
             **{k:int(val[col])for k,val in aux.items() if k!='point'})
        for j,target in enumerate(channels):
            point,wins=comparison['compared'][i,j]
            z['beats_'+target]=int(wins)
            if target in contrast[:-1]:
                stop=contrast.index(target)
                if target=='G':
                    # P28 uses a tolerance on K AP for the "improves G" bit.
                    z['improve']=int(q[col,8]>q[ix['G'][i],8]+TOL) if d==K else int(point)
                for c,key in enumerate(('normal','micro','other')):
                    both,neither,up,down,up_high,down_high=comparison['alerts'][i,stop,c]
                    movements.append(dict(case=task,against=target,stratum=key,both=both,neither=neither,
                          gain=up,loss=down,gain_upper=up_high,loss_upper=down_high))
            if target in ('AP192','G','Bm','best24'):
                key=contrast.index(target)
                u=comparison['stats'][i,key]
                differences.append(dict(case=task,against=target,point=point,passed=wins,
                   **{m+'_'+k:y for m,vals in zip(METRICS,u,strict=True)
                       for k,y in zip(('delta','lower','upper'),vals[:3],strict=True)}))
        if d!=K:
            deletion=x['omissions'][col]
            mi,fp,auc=deletion.min(0)
            z.update(min_micro=mi,min_fp=fp,min_auc=auc)
            for j,k in enumerate(cats):
                a,b,c=deletion[j]
                omissions.append(dict(case=task,omitted=k,micro=a,fp_margin=b,auroc=c,
                                      retained=int(a>0 and b>=0 and c>=-TOL)))
        for j,k in enumerate(cats):
            act=product==j
            rowp=dict(case=task,category=k,threshold=x['cuts'][j,col],
                      **dict(zip(RAW,x['products'][j,:,col],strict=True)))
            for u,group in enumerate(('normal','micro','other')):
                rowp[group+'_upper']=int((high[i]&act&(x['labels']==u)).sum())
            stratified.append(rowp)
        summary.append(z)
    output('paired',differences)
    output('alerts',movements)
    if omissions:
        output('omissions',omissions)
    for a in range(0,len(stratified),12000):
        output(f'products-{1+a//12000}',stratified[a:a+12000])
    output('summary',summary)
    rec=dict(stamp=stamp,dataset=d,files=store,source=hashfile(__file__),archive=archive,
             inputs={k:hashfile(run_dir(k)/'accepted.json') for k in (source(d),tag(d))},
             channels=list(channels),contrast=list(contrast),metrics=list(METRICS))
    s.rs.fixed(RW/(d+'.json'),rec,verify)
    print(d,{k:r['rows']for k,r in store.items()},'seconds',round(time.time()-start,2),flush=True)
    return summary,quality


def joint(stamp,items,parts,verify):
    cases,cols,names,ix=items
    rows=[]
    for i,row in enumerate(cases):
        info=dict(row)
        for k,ids in ix.items():
            for gate in ('raw','full'):
                info[k+'_'+gate]=int(all(parts[d][1][ids[i]][gate]for d in DS))
        info['improves']=int(all(parts[d][0][i]['improve'] for d in DS))
        for k,field,prior in QUESTIONS:
            require(not row[prior]or int(row[prior])==info[k+'_'+field],'prior gate')
        if row['better']:
            require(int(row['better'])==info['improves']*info['W_full'],'prior improvement')
        for d in DS:
            z=parts[d][0][i]
            require(z['case']==info['case'],'scope')
            target=parts[d][1][ix['W'][i]]
            fields=('micro_tp','fp','tp','auc','ap','micro05')
            info.update({d+'_'+k:target[k]for k in fields})
            info.update({d+'_'+k:z[k]for k in ('best24','AP192','beats_G','beats_Bm')})
            if d!=K:
                info.update({d+'_'+k:z[k]for k in ('min_micro','min_fp','min_auc','only_fp')})
        info['extra_fp']=int(info['W_full']and min(info[d+'_min_fp']for d in (V,M))>0)
        info['extra_both']=int(info['extra_fp']and min(info[d+'_min_micro']for d in (V,M))>1)
        rows.append(info)
    table=checked_csv(LOC/'overview.csv',rows,verify)
    s.rs.fixed(RW/'accepted.json',dict(stamp=stamp,files={d:hashfile(RW/(d+'.json'))for d in DS},
                   overview=table,source=hashfile(__file__)),verify)
    print('overview',table,'extra',sum(r['extra_both'] for r in rows if r['group']=='complete'),flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    install()
    version=check()
    items=data()
    parts={d:publish(d,version,items,args.verify)for d in DS}
    joint(version,items,parts,args.verify)
