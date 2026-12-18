"""P24b. Compare the four settings on the very same gate state, including the failures."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import multiprocessing as mp
import numpy as np

import ca_retry as cr
import ca_grid as g
from ca_grid import (p,pr,se,s,DS,SIGNALS,REF,install,hashfile,load,run_dir,digest,
       require,csv_rows,checked_csv,V,M,K,ev,R,TAG,OUT,HERE,LOCK,ENDPOINTS,N,INDEX,ALL,ANCHORS,COLS)
import ca_anchors as am
from se_metrics import METRICS,METHODS
from se_read import DIRECTIONS,W,U,L,AP,Bm,Rm,CL,CT
TOL=ev.TOL
MOVES=('base','left','right','both')
FOCUS=('CA0212','CA0383')
PANELS=('AP192','previous','expanded','all12','spare')


def signed():
    install()
    cr.ca.check()
    rec=cr.verify_run()
    root=run_dir(TAG)
    require(rec['run']==root.name and rec['config']==hashfile(root/'config.json')and
          rec['header']==hashfile(root/'anchors.json'),'receipt')
    for k,v in rec['tables'].items():
        require(v['sha256']==hashfile(OUT/(k+'.csv')),'grid indices')
    for k,h in rec['signals'].items():
        record=root/(k+'.json')
        require(h==hashfile(record) and load(record)['sha256']==hashfile(root/(k+'.npz')),
                'grid file')
    require(load(root/'anchors.json')['sha256']==hashfile(root/'anchors.npz'),'replay')
    return root,rec


def table(name,record,verify):
    info=checked_csv(OUT/(name+'.csv'),record,verify)
    require(info['bytes']<5_000_000,'split table '+name)


def runs(z,values):
    x,y=ev.regions(values[None,:])[-2:]
    if not len(x):
        return 0,0.,None,None
    widths=z[y-1]-np.r_[-np.inf,z][x]
    j=np.argmax(widths)
    if not np.isfinite(widths[j]):
        return len(x),None,None,None
    return len(x),float(widths[j]),float(z[x[j]-1]),float(z[y[j]-1])


def patterns(x):
    parts=np.bincount(x.astype(np.int16).T@np.asarray([1,2,4,8]),minlength=16)
    require(parts.sum()==x.shape[1],'four corner code')
    return parts


def difference(v):
    before,first,second,both=v
    delta=np.stack([first-before,both-second,second-before,both-first])
    cross=both-first-second+before
    require(np.allclose(delta[1]-delta[0],cross,atol=TOL,rtol=0)and
            np.allclose(delta[3]-delta[2],cross,atol=TOL,rtol=0),'difference in differences')
    return delta,cross


def each(task):
    root,name,verify=task
    with np.load(root/(name+'.npz'),allow_pickle=False)as src:
        parts={k:src[k]for k in src.files}
    z,ix,flag,spare=g.lines(parts)
    tiers=tuple((flag[:,:,i]&1)>0 for i in range(3))+(flag[:,:,-1]==p.ALL,spare)
    records=[]
    intervals=[]
    for i,r in enumerate(g.index_rows()):
        row=dict(**r,signal=name)
        for k,zones in zip(PANELS,tiers,strict=True):
            good=zones[i]
            row[k]=int(good.sum())
            row[k+'_runs'],row[k+'_width'],row[k+'_left'],row[k+'_right']=runs(z,good)
            if k in ('expanded','all12','spare'):
                for a,b in se.segments(good):
                    left,right,width=ev.interval(z,a,b)
                    require(np.isfinite(width),'unbounded complete win')
                    intervals.append(dict(signal=name,index=i,arm=r['arm'],condition=k,first=a,last=b-1,
                        left=left,right=right,width=width,states=b-a))
        records.append(row)
    table('per_signal/'+name+'_lines',records,verify)
    if intervals:
        table('per_signal/'+name+'_intervals',intervals,verify)
    rect_data=[]
    slopes=[]
    fixed=[]
    samples=[]
    for rect in g.rectangles():
        mark=dict(rect=rect['rect'],signal=name,family=rect['family'],axis1=rect['axis1'],axis2=rect['axis2'])
        ks=[rect['i'+str(i)]for i in range(4)]
        for k,zones in zip(PANELS,tiers,strict=True):
            x=zones[ks]
            counts=patterns(x)
            row=dict(**mark,condition=k,baseline=int(x[0].sum()),first=int(x[1].sum()),
                     second=int(x[2].sum()),both=int(x[3].sum()),only_both=int(counts[8]),
                     lost=int((~x[3]&(x[1]|x[2])).sum()))
            row.update({'code_'+str(j):int(value)for j,value in enumerate(counts)})
            row['only_runs'],row['only_max_width'],row['only_left'],row['only_right']=runs(z,
                          x[3]&~x[:3].any(0))
            rect_data.append(row)
        v=np.stack([g.samples(parts,ix,i)for i in ks])
        delta,cross=difference(v)
        require(np.allclose(cross[-1],0,atol=TOL,rtol=0),'fixed low limit')
        for j,label in enumerate(COLS):
            y=cross[:,j]
            r=dict(**mark,metric=label,positive=int((y>TOL).sum()),negative=int((y<-TOL).sum()),
                 tied=int((abs(y)<=TOL).sum()),lowest=y.min(),highest=y.max(),median=np.median(y),
                 strength_1_first=delta[0,:,j].mean(),strength_1_last=delta[1,:,j].mean(),
                 strength_2_first=delta[2,:,j].mean(),strength_2_last=delta[3,:,j].mean(),
                 signflip_1=int(((delta[0,:,j]>TOL)&(delta[1,:,j]<-TOL)|
                              (delta[0,:,j]<-TOL)&(delta[1,:,j]>TOL)).sum()),
                 signflip_2=int(((delta[2,:,j]>TOL)&(delta[3,:,j]<-TOL)|
                              (delta[2,:,j]<-TOL)&(delta[3,:,j]>TOL)).sum()))
            require(r['positive']+r['negative']+r['tied']==len(z),'sign components')
            slopes.append(r)
        if rect['rect'] in FOCUS:
            for sig,t,low in ANCHORS:
                if name!=sig or rect['low']!=low:
                    continue
                at=np.searchsorted(z,t)
                for j,c in enumerate(COLS):
                    row=dict(**mark,t=t,index=at,metric=c,diff=cross[at,j])
                    row.update(zip(MOVES,v[:,at,j],strict=True))
                    row.update(zip(('first_before','first_after','second_before','second_after'),delta[:,at,j],strict=True))
                    fixed.append(row)
            for k,states in zip(PANELS,tiers,strict=True):
                x=states[ks].astype(np.int8)
                code=(np.array([1,2,4,8])@x)
                for a,b in zip(np.flatnonzero(np.r_[True,np.diff(code)!=0]),
                    np.flatnonzero(np.r_[np.diff(code)!=0,True])+1,strict=True):
                    left,right,width=ev.interval(z,a,b)
                    samples.append(dict(signal=name,rect=rect['rect'],condition=k,code=int(code[a]),
                      first=a,last=b-1,states=b-a,left=left if np.isfinite(left)else None,
                      right=right if np.isfinite(right)else None,width=width if np.isfinite(width)else None))
    table('per_signal/'+name+'_interactions',rect_data,verify)
    table('per_signal/'+name+'_differences',slopes,verify)
    print(name,len(rect_data),len(slopes),len(intervals),flush=True)
    return records,rect_data,fixed,samples


def contrasts(index,arrays):
    q=arrays['pooled_observed']
    held=arrays['omit_ok']
    gate=arrays['ks_stage']
    pref=arrays['ks_preference']
    worst=arrays['ks_omit_extrema']
    tests=arrays['readout_wins']
    results=[]
    all_rows=[]
    for i,r in enumerate(index):
        for a,direction in enumerate(DIRECTIONS):
            core=dict(**r,direction=direction)
            method=tests[i,a,:,W]
            row=dict(**core,wins=int(method[0].sum()),rules=int(method.all(1).sum()),
                 all24=int(method[0].all()),mask=ev.string(method[0]@ev.BITS),omissions=held[:27,i,a,0,W].sum())
            row.update(zip(am.STAGES,gate[i,a].astype(int),strict=True))
            for side,k in enumerate(('low','high')):
                for col,label in enumerate(('ap','auroc')):
                    z=k+'_'+label
                    row[z]=pref[i,a,0,side,col]
                    row[z+'_rounded']=pref[i,a,1,side,col]
                    row[z+'_worst']=worst[i,a,:,side,col,0].min()
            diff=q[:2,i,a,0,W,5]-q[:2,i,a,0,Bm,5]
            row.update(V_iso=diff[0],M_iso=diff[1],iso_gain=int((diff>TOL).all()),
                passed=int(method[0].all() and gate[i,a,1] and (diff>TOL).all()),
                passed_stronger=int(method[0].all()and gate[i,a,2]and (diff>TOL).all()),
                stable=int(method.all()and gate[i,a,1]and (diff>TOL).all()))
            for j,name in enumerate(METHODS):
                detail=dict(**core,method=name,wins=int(tests[i,a,0,j].sum()),
                        rules=int(tests[i,a,:,j].all(1).sum()))
                for z,ds in enumerate(DS):
                    detail.update(zip((ds+'_'+v for v in METRICS),q[z,i,a,0,j],strict=True))
                if j==W:
                    row.update(detail)
                all_rows.append(detail)
            results.append(row)
    return results,all_rows


def replay(arrays,verify):
    cases=csv_rows(se.OUT/'cases.csv')
    require([x['case'] for x in cases]==[f'SE{i+1:04d}'for i in range(459)],'case order')
    out=[]
    for i,v in enumerate(cases):
        q={x:v[x] for x in ('case','arm','signal','t','low','high')}
        q.update(zip(am.STAGES,arrays['replay_stage'][i].astype(int),strict=True))
        q.update(zip(se.GROUPS,arrays['replay_groups'][i].astype(int),strict=True))
        for k,side in enumerate(('low','high')):
            for j,metric in enumerate(('ap','auroc')):
                key=side+'_'+metric
                q[key]=arrays['replay_preference'][i,0,k,j]
                q[key+'_rounded']=arrays['replay_preference'][i,1,k,j]
                q[key+'_worst']=arrays['replay_omit_extrema'][i,:,k,j,0].min()
        out.append(q)
    table('replay',out,verify)
    table('replay_groups',[dict(group=k,**dict(zip(('cases',)+am.STAGES,x,strict=True)))
                for k,x in zip(se.GROUPS,arrays['replay_group_counts'],strict=True)],verify)


def main(verify,workers):
    root,rec=signed()
    index=load(root/'anchors.json')['index']
    with np.load(root/'anchors.npz',allow_pickle=False) as read:
        arrays={k:read[k]for k in read.files}
    results,all_rows=contrasts(index,arrays)
    table('checks',results,verify)
    table('counterfactual',all_rows,verify)
    replay(arrays,verify)
    tasks=[(root,k,verify)for k in SIGNALS]
    with mp.Pool(workers) as pool:
        panels=pool.map(each,tasks)
    lines,rect,fixed,samples=([r for item in panels for r in item[j]]for j in range(4))
    table('corners',fixed,verify)
    table('changes',samples,verify)
    summary=[]
    interactions=[]
    for k in PANELS:
        count=sum(x[k]for x in lines)
        if k in rec['counts']:
            require(count==rec['counts'][k],'joint counts')
        for sig in (*SIGNALS,'ALL'):
            sample=[r for r in lines if sig in ('ALL',r['signal'])]
            passed=[r for r in sample if r[k]]
            summary.append(dict(condition=k,signal=sig,lines=len(passed),distinct=len({x['index']for x in passed}),
                 runs=sum(x[k+'_runs']for x in passed),states=sum(x[k]for x in passed)))
            for family in ('ALL','two_change','D_state','scale_C'):
                cases=[r for r in rect if r['condition']==k and sig in ('ALL',r['signal'])and family in ('ALL',r['family'])]
                interactions.append(dict(condition=k,signal=sig,family=family,panels=len(cases),
                    joint=sum(r['both']>0 for r in cases),only_joint=sum(r['only_both']>0 for r in cases),
                    single_lost=sum(r['lost']>0 for r in cases),
                    only_states=sum(r['only_both']for r in cases),lost_states=sum(r['lost']for r in cases)))
    table('summary',summary,verify)
    table('interactions',interactions,verify)
    print([r for r in summary if r['signal']=='ALL'],len(results),len(all_rows),verify,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    main(args.verify,args.workers)

