"""P28e. All per-case results and paired distance effects, including no-overlap cells."""
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
import ce_run as run
from ce_run import (BASE,OUT,DEST,load,require,install,hashfile,digest,DOSES,STRATEGIES,RULES,
                    SCORES,RANK,DRAWS,FIELDS,TOL,it,tx,replay)
SOURCE=BASE/'summary'
LABELS=('normal','micro','other')
METHODS=('near','far','random')
COUNTS=('ap_up','ap_down','rounded_up','rounded_down','above_G','above_both_G','above_both_W',
     'farther','closer','unchanged_distance','different_routes','different_scores','tied_ap',
     'positive_if_farther','positive_if_closer','separated_route','positive_if_separated',
     'identical_mix','changed_AP_without_moving_normal')


def check():
    stamp=load(DEST/'accepted.json')
    proof=load(DEST/'protocol.json')
    require(stamp['protocol']==hashfile(DEST/'protocol.json')and stamp['stamp']==digest(
        {k:v for k,v in stamp.items()if k!='stamp'})and len(stamp['files'])==112 and
        all(hashfile(run.HERE/k)==v for k,v in proof['files'].items())and
        proof['parent']==hashfile(tx.DEST/'accepted.json')==run.SIGNED and proof['draws']==DRAWS and
        proof['rules']==list(RULES)and proof['methods']==list(METHODS)and
        proof['metrics']==list(SCORES)and proof['diag']==list(FIELDS),'P28e protocol')
    return proof,stamp['files']


def metrics(v):
    return {name:v[...,i].mean()for i,name in enumerate(SCORES)}


def aggregate_one(j,a,h,ctx,y,out):
    x=a['scores'][j]
    v=a['diag'][j]
    g,w=a['original']
    mix=a['classes'][j]
    change=x-w
    rows=out['method']
    for pos,strategy in enumerate(STRATEGIES):
        raw=x[pos,h]
        delta=change[pos,h]
        indicators=v[pos,h]
        mu=mix[pos,h]
        over=raw>g+TOL
        gain=delta>TOL
        agree=np.abs(raw[:,1]-w[1])<=TOL
        rows.append(dict(**ctx,strategy=strategy,draws=DRAWS,**metrics(delta),
            **{key:indicators[:,i].mean()for i,key in enumerate(FIELDS)},
            **{key:(mu[:,i]-a['source_classes'][i]).mean()for i,key in enumerate(LABELS)},
            ap_up=gain[:,1].sum(),ap_down=(delta[:,1]<-TOL).sum(),tied_ap=agree.sum(),
            rounded_up=gain[:,3].sum(),rounded_down=(delta[:,3]<-TOL).sum(),above_G=over[:,1].sum(),
            above_both_G=(over[:,1]&over[:,3]).sum(),above_both_W=(gain[:,1]&gain[:,3]).sum(),
            q025=np.quantile(delta[:,1],.025),q975=np.quantile(delta[:,1],.975)))
    for left,right in ((0,1),(0,2),(2,1)):
        delta=x[left,h]-x[right,h]
        raw=delta[:,1]
        move=mix[left,h]-mix[right,h]
        gap=v[right,h,:,0]-v[left,h,:,0]
        diff=(a['test_U'][j,left,h]!=a['test_U'][j,right,h])
        different=diff.any(-1)
        amount=np.unpackbits(a['test_U'][j,left,h]^a['test_U'][j,right,h],axis=-1,count=len(y),bitorder='little')
        present=(np.abs(delta)>TOL).any(-1)
        above=raw>TOL
        below=raw< -TOL
        up=gap>TOL
        down=gap< -TOL
        shared=(move==0).all(-1)
        sep=up&different
        require(np.all(~present|different)and np.array_equal(amount.any(-1),different)and
                (ctx['rule'] in ('free','same_volume')or shared.all()),'pairing')
        out['contrast'].append(dict(**ctx,left=STRATEGIES[left],right=STRATEGIES[right],
           draws=DRAWS,changed=v[left,h,:,1].mean(),distance_gap=gap.mean(),route_hamming=amount.sum(1).mean(),
           **metrics(delta),**{key:move[:,i].mean()for i,key in enumerate(LABELS)},
           ap_up=above.sum(),ap_down=below.sum(),tied_ap=(~(above|below)).sum(),
           rounded_up=(delta[:,3]>TOL).sum(),rounded_down=(delta[:,3]<-TOL).sum(),
           farther=up.sum(),closer=down.sum(),unchanged_distance=(~(up|down)).sum(),
           positive_if_farther=(above&up).sum(),positive_if_closer=(above&down).sum(),
           different_routes=different.sum(),different_scores=present.sum(),identical_mix=shared.sum(),
           separated_route=sep.sum(),positive_if_separated=(above&sep).sum(),
           changed_AP_without_moving_normal=((~amount[:,y==0].any(-1))&(above|below)).sum(),
           q025=np.quantile(raw,.025),q975=np.quantile(raw,.975)))
    return change


def process(case,rank,f,files,out):
    path=DEST/(f+'.npz')
    require(hashfile(path)==files[f],'case '+f)
    with np.load(path,allow_pickle=False)as archive:
        a={k:archive[k]for k in archive.files}
    y=a['labels']
    require(a['scores'].shape==(8,3,4,DRAWS,4)and a['classes'].shape==(8,3,4,DRAWS,3)and
            np.array_equal(a['diag'][0,:,:,0,1],a['diag'][1,:,:,0,1]),'case shape')
    out['sites'].append(dict(case=case,rank=rank,distinct_routes=int(a['unique']),
        U=a['actual'].sum(),H=a['H'].sum(),**dict(zip(LABELS,a['source_classes'],strict=True)),
        **{u+'_'+k:v for u,row in zip(('G','W'),a['original'],strict=True) for k,v in zip(SCORES,row,strict=True)}))
    for h,dose in enumerate(DOSES):
        changes={}
        for j,rule in enumerate(RULES):
            ctx=dict(case=case,rank=rank,rule=rule,dose=dose)
            changes[rule]=aggregate_one(j,a,h,ctx,y,out)
        for total,x1,x2 in (('all','normal','positive'),('positive','micro','other')):
            interaction=changes[total]-changes[x1]-changes[x2]
            for i,strategy in enumerate(STRATEGIES):
                v=interaction[i,h]
                out['interaction'].append(dict(case=case,rank=rank,rule=total,dose=dose,strategy=strategy,
                    draws=DRAWS,**metrics(v),ap_up=(v[:,1]>TOL).sum(),ap_down=(v[:,1]<-TOL).sum(),
                    q025=np.quantile(v[:,1],.025),q975=np.quantile(v[:,1],.975)))


def collapse(rows):
    groups=defaultdict(list)
    keys=[k for k in ('rank','rule','dose','strategy','left','right')if k in rows[0]]
    for r in rows:
        if r['case']!='CQ01855':
            groups[tuple(r[k]for k in keys)].append(r)
    result=[]
    for levels,group in groups.items():
        require(len(group)==len(set(r['case']for r in group))==13,'same 13 positions')
        values={}
        for k in group[0]:
            if k=='case'or k in keys or k in ('q025','q975'):
                continue
            total=sum(v[k]for v in group)
            values[k]=int(total) if k in (*COUNTS,'draws') else total/13
        result.append(dict(**dict(zip(keys,levels,strict=True)),**values,
            above_mean=sum(v['ap']>TOL for v in group),below_mean=sum(v['ap']< -TOL for v in group),
            above_lower=sum(v['q025']>TOL for v in group),below_upper=sum(v['q975']< -TOL for v in group)))
    return result


def collect(verify):
    cfg,files=check()
    out=defaultdict(list)
    for case in cfg['cases']:
        for q in RANK:
            process(case,q,case+'-'+q,files,out)
        print('collapsed',case,flush=True)
    for k in ('method','contrast','interaction'):
        out[k+'_total']=collapse(out[k])
    rec={k:replay.checked_csv(OUT/(k+'.csv'),values,verify)for k,values in out.items()}
    require(all(v['bytes']<4900000 for v in rec.values()),'portable tables')
    proof=dict(archives=hashfile(DEST/'accepted.json'),script=hashfile(__file__),tables=rec)
    it.write_json(SOURCE/'accepted.json',dict(**proof,stamp=digest(proof)),verify,False)
    print('verified' if verify else 'signed',{k:v['rows'] for k,v in rec.items()},flush=True)


if __name__=='__main__':
    args=ArgumentParser()
    args.add_argument('--verify',action='store_true')
    par=args.parse_args()
    install()
    collect(par.verify)
