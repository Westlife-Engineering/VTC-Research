"""Reconstruct P24's case set from all signed passing runs, without rescoring unchosen thresholds."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'gate_precision'),str(HERE.parent/'transmission')]
import precision_report as pr
from precision_report import (p,s,scan,w,DS,SIGNALS,REF,install,hashfile,load,run_dir,digest,
       require,csv_rows,checked_csv,V,M,K,g,KEYS,ev)
from common6 import R
from authority import AUTH,allocate
OUT=HERE/'results'
ROOT=R/'extension/switch_effects'
LOCK=ROOT/'seal.json'
GROUPS=('official','widest','all12','point','M15','iso26','slack')
BYARM={a:i for i,a in enumerate(KEYS)}


def segments(x):
    change=np.diff(np.asarray(x,np.int8),prepend=np.int8(0),append=np.int8(0))
    return zip(np.flatnonzero(change>0),np.flatnonzero(change<0),strict=True)


def signed_cases():
    version=pr.pr.check()
    limits=pr.criteria(csv_rows(p.OUT/'controls.csv'))
    runnerup=sorted(set(int(r['inclusive_fp'])for r in csv_rows(p.OUT/'controls.csv')
                   if r['dataset']==V))[1]
    require(runnerup==51 and limits[V]['inclusive_fp']==48,'control frontier')
    cases={}
    origins=[]
    aggregate=Counter()
    for signal in SIGNALS:
        root,rec,z,axes,ix=pr.signed(signal,version)
        rsv,rows=pr.load_res(signal)
        by=defaultdict(list)
        for r in rows:
            by[r['arm']].append(r)
        widest={k:max(rr,key=lambda x:float(x['right'])-float(x['left']))['row'] for k,rr in by.items()}
        for a,b in scan.chunks():
            chosen=[(i,k)for i,k in enumerate(KEYS[a:b]) if k in by]
            if not chosen:
                continue
            with pr.block(root,rec,a,b)as part:
                data={d+'_'+k:part[d+'_'+k]for d in DS for k in
                          (('alarms','rank')if d!=K else ('rank',))}
                offsets=part['joint_first']
                flags=part['joint_values'][:,-1]
            for j,k in chosen:
                actual,margin=pr.details(data,limits,ix,j)
                pair=g.PROBES[k]
                for r in by[k]:
                    beg,last,sub=map(int,(r['first'],r['last'],r['start']))
                    ids=np.arange(beg,last+1)
                    rz=rsv[sub:sub+len(ids)]
                    status=flags[np.searchsorted(offsets,j*len(z)+ids,side='right')-1]
                    all12=status==p.ALL
                    require(np.all(status&1),'raw pass required')
                    strict=all12.copy()
                    relaxed=(status&14)==14
                    for d in (V,M):
                        for rule in p.ALERT:
                            key=d+'_'+rule+'_'
                            mi=margin[key+'micro'][ids]
                            fp=margin[key+'fp'][ids]
                            extra=runnerup-limits[V]['inclusive_fp'] if d==V and rule=='inclusive' else 0.
                            strict&=(mi>=2)&(fp>=1)
                            relaxed&=(mi>0)&(fp+extra>=0)
                    aggregate.update(dict(official=len(ids),all12=int(all12.sum()),
                           slack=int(strict.sum()),relaxed=int(relaxed.sum())))

                    def add(group,x,y,level=None):
                        left,right,width=ev.interval(z,beg+x,beg+y)
                        t=(left+right)/2 if level is None else float(level)
                        idx=int(np.searchsorted(z,t))
                        require(np.isfinite(t) and beg+x<=idx<beg+y,'threshold mismatch')
                        tag=signal,k,t
                        if tag not in cases:
                            info=rz[idx-beg]
                            row=dict(case=f'SE{len(cases)+1:04d}',arm=k,signal=signal,t=t,index=idx,
                                  low=pair['low'],high=pair['high'],rule=int(status[idx-beg]),
                                  V_omit=int(info[7]),M_omit=int(info[8]),iso=int(info[17]),
                                  sync=int(info[15]),spare=int(strict[idx-beg]))
                            row.update({key:int(v[idx]) if key.endswith(('_micro','_fp')) else float(v[idx])
                                             for key,v in actual.items()})
                            cases[tag]=row
                        row=cases[tag]
                        origins.append(dict(case=row['case'],group=group,source=r['row'],arm=k,
                            signal=signal,t=t,first=beg+int(x),last=beg+int(y)-1,left=left,right=right,
                            states=int(y-x),width=width))
                    add('official',0,len(ids))
                    if widest[k]==r['row']:
                        add('widest',0,len(ids))
                    for sig,key,t in pr.POINTS:
                        if (sig,key)==(signal,k) and beg<=np.searchsorted(z,t)<=last:
                            v=int(np.searchsorted(z,t))-beg
                            add('point',v,v+1,t)
                    for name,mask in [('all12',all12),('slack',strict),('M15',rz[:,8]==15),
                         ('iso26',(rz[:,15]>0)&(rz[:,17]>0)&(rz[:,7]+rz[:,8]>=26))]:
                        for x,y in segments(mask):
                            add(name,x,y)
    actual=[r for r in origins if r['group']=='all12']
    prev=csv_rows(p.OUT/'robust.csv')
    require({(r['arm'],r['signal'],r['t']) for r in actual}==
            {(r['arm'],r['signal'],float(r['t']))for r in prev},'all12 recovery')
    counts={name:sum(r['group']==name for r in origins) for name in GROUPS}
    require([counts[h]for h in GROUPS[:4]]==[358,169,105,5] and
            aggregate==dict(official=81279,all12=13984,slack=1759,relaxed=24040),'origin coverage')
    return list(cases.values()),origins,counts,dict(aggregate)


if __name__=='__main__':
    install()
    rows,links,counts,total=signed_cases()
    print(len(rows),len(links),counts,total)
    print(sorted(set(r[k]for r in rows for k in ('low','high'))))
