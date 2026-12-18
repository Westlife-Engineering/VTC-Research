"""P28d joint outcomes and dose responses for the three anchor-matched interventions."""
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
import tx_run as tx
from tx_run import (DS,V,M,K,LABELS,STRATEGIES,DOSES,DRAWS,TRAITS,TESTS,RANK,BASE,
                    OUT,DEST,load,require,hashfile,replay,install,TOL,SEED)

FOLDER=BASE/'summary'
DEST_TABLE=OUT.parent/'summary'
VAL=('micro_tp','fp','tp','auc','ap','micro05','rounded_auc','rounded_ap')
IX=[TRAITS.index(k)for k in VAL]


def proof():
    rec=load(DEST/'accepted.json')
    config=load(DEST/'protocol.json')
    require(rec['protocol']==hashfile(DEST/'protocol.json')and
          all(hashfile(tx.HERE/k)==v for k,v in config['files'].items())and
          all(hashfile(OUT/(k+'.csv'))==v['sha256']for k,v in rec['tables'].items())and
          config['conditions']==list(TESTS)and config['rank']==list(RANK)
          and config['metrics']==list(TRAITS)and config['draws']==DRAWS
          and config['strategies']==list(STRATEGIES)and config['doses']==list(DOSES)
          and len(rec['files'])==140,'P28d input identity')
    return config['branches'],rec['files']


def tables(d,case,q,arrays,cats,acc):
    conditions=LABELS if q=='all'else ('test',)
    original=arrays['original'][1]
    scores=arrays['scores']
    labels=arrays['labels']
    flags=arrays['flags']
    terms=arrays['products']
    omit=arrays['omit']
    baseline=arrays['base_products'][1]
    tdist=arrays['test_distance'].mean(2)
    ntest=arrays['test_changed'][:,:,0]
    cdist=arrays['cal_distance'].mean(2) if q=='all'else np.zeros_like(tdist)
    ncal=arrays['cal_changed'][:,:,0] if q=='all'else np.zeros_like(ntest)
    shape=(len(STRATEGIES),len(DOSES),DRAWS,len(conditions))
    require(flags.shape==shape+(len(TESTS),) and terms.shape==shape+(len(cats),len(TRAITS)) and
       scores.shape==shape+(len(TRAITS),) and np.array_equal(terms[...,0:3].sum(-2),scores[...,0:3])and
       np.allclose(terms[...,9].sum(-1),scores[...,9]*np.sum(labels==1),rtol=0,atol=1e-10) and
       np.allclose(terms[...,7:9].mean(-2),scores[...,7:9],rtol=0,atol=TOL),'score units')
    if q=='all':
        require(np.array_equal(scores[:,:,:,1,7:],scores[:,:,:,2,7:])and
               np.allclose(scores[:,:,:,0,7:],original[None,None,None,7:],atol=TOL,rtol=0),
               'rank invariance')
    diff=scores[...,IX]-original[IX]
    avg=diff.mean(2)
    low,high=np.quantile(diff,(.025,.975),axis=2)
    neg=(diff < -TOL).sum(2)
    pos=(diff > TOL).sum(2)
    increase=(diff[...,2]-diff[...,0])
    pt=(terms[...,IX]-baseline[:,IX]).mean(2)
    for i,j,x in np.ndindex(len(STRATEGIES),len(DOSES),len(conditions)):
        name=dict(case=case,dataset=d,rank=q,strategy=STRATEGIES[i],dose=DOSES[j],scope=conditions[x])
        a,b=int(conditions[x]!='test'),int(conditions[x]!='calibration')
        shifts=dict(cal_images=ncal[i,j]*a,test_images=ntest[i,j]*b,cal_distance=cdist[i,j]*a,
                    test_distance=tdist[i,j]*b)
        vals=avg[i,j,x]
        key=4 if d==K else 3
        gain=diff[i,j,:,x,key]
        acc['mean'].append(dict(**name,**shifts,**dict(zip(VAL,vals,strict=True)),draws=DRAWS,
            other_tp=increase[i,j,:,x].mean(),other_loss=int((increase[i,j,:,x]<0).sum()),
            other_gain=int((increase[i,j,:,x]>0).sum()),primary_over_W=int(pos[i,j,x,key]),
            primary_under_W=int(neg[i,j,x,key]),primary_q025=low[i,j,x,key],primary_q975=high[i,j,x,key],
            **dict(zip(TESTS,flags[i,j,:,x].sum(0),strict=True))))
        if q=='all':
            for c,keyname in enumerate(cats):
                v=pt[i,j,x,c]
                acc['products'].append(dict(**name,product=keyname,**dict(zip(VAL,v,strict=True)),
                    other_tp=v[2]-v[0],retained=''if d==K else int(omit[i,j,:,x,c].sum())))
        for k in range(i+1,len(STRATEGIES)):
            gap=diff[i,j,:,x]-diff[k,j,:,x]
            t=gap[:,key]
            acc['contrasts'].append(dict(**name,against=STRATEGIES[k],**shifts,
                  **dict(zip(VAL,gap.mean(0),strict=True)),positive=int((t>TOL).sum()),
                  negative=int((t< -TOL).sum()),q025=np.quantile(t,.025),q975=np.quantile(t,.975)))
    return flags


def run(verify):
    cases,receipts=proof()
    acc=defaultdict(list)
    names={d:sorted({r['category']for r in tx.cd.cohort(d,'test')[1]})for d in DS}
    for case in cases:
        flags=[]
        for d in DS:
            for k in (RANK if d==K else ('all',)):
                key=f'{d}/{case}-{k}.npz'
                path=DEST/key
                require(hashfile(path)==receipts[key],'archive '+key)
                with np.load(path,allow_pickle=False)as f:
                    data=tables(d,case,k,f,names[d],acc)
                if k=='all':
                    flags.append(data)
        joint=np.logical_and.reduce(flags)
        for i,j,r in np.ndindex(len(STRATEGIES),len(DOSES),len(LABELS)):
            n=joint[i,j,:,r]
            acc['joint'].append(dict(case=case,strategy=STRATEGIES[i],dose=DOSES[j],scope=LABELS[r],
               draws=DRAWS,**dict(zip(TESTS,n.sum(0),strict=True))))
        print('collapsed',case,flush=True)
    for group,tests in [('mean',(*VAL,'other_tp','cal_images','test_images','cal_distance','test_distance',
                                 'primary_over_W','primary_under_W',*TESTS)),('joint',TESTS)]:
        sets=defaultdict(list)
        for r in acc[group]:
            if r['case']==cases[-1]:
                continue
            sets[(r.get('dataset','joint'),r.get('rank','all'),r['strategy'],r['dose'],r['scope'])].append(r)
        for (d,q,strategy,dose,mode),rows in sets.items():
            require(len(rows)==13,'same 13 locations')
            fields={k:(sum(x[k]for x in rows)if k in (*TESTS,'primary_over_W','primary_under_W')
                       else sum(x[k]for x in rows)/len(rows))for k in tests}
            summary=dict(dataset=d,rank=q,strategy=strategy,dose=dose,scope=mode,draws=len(rows)*DRAWS,**fields)
            if d!='joint':
                key='ap' if d==K else 'auc'
                summary['w_stronger_mean']=sum(x[key]<-TOL for x in rows)
                summary['w_stronger_upper']=sum(x['primary_q975']< -TOL for x in rows)
            acc['total'].append(summary)
    tables_signed={k:replay.checked_csv(DEST_TABLE/(k+'.csv'),v,verify)for k,v in acc.items()}
    replay.s.rs.fixed(FOLDER/'accepted.json',dict(source=hashfile(DEST/'accepted.json'),tables=tables_signed,
                       script=hashfile(__file__),cases=cases),verify)
    print('dose summaries',verify,{k:len(v)for k,v in acc.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    install()
    run(args.verify)

