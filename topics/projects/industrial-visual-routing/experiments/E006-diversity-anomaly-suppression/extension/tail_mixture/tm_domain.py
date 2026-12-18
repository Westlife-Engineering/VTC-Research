"""P39. Product metrics and same-resample stability around the weighted-tail optimum."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np
import tm_results as s
from tm_results import t, ix, pp, tm_replay, tm_points

FIXED=176
LEVELS=(6,7,8)
END=Path(__file__).resolve().parent/'results'/'domain'
EXPECTED='9aab89f309c6f50a0dfc9a2c9a6c01805159eea0a024ac6c2b4ad5720e4a60cd'


def grid(x,r):
    return x['risk_cuts'][slice(*x['risk_cut_offsets'][r:r+2])]


def groups(x,r=FIXED):
    loc=x['loc']
    a,b=x['offsets'][r:r+2]
    ids=np.arange(a,b)
    return [ids[(loc[ids,0]==r*15+j)&(loc[ids,1]==2)]for j in LEVELS]


def windows(x):
    source=groups(x)
    axis=grid(x,FIXED)
    loc=x['loc']
    lo=np.searchsorted(axis,1.30)
    rows=[]
    for cp,ids in zip(LEVELS,source):
        for k in ids:
            if 1.23<=axis[loc[k,2]]<=1.4:
                rows.append(int(k))
    conditions=[]
    for left,right in ((1.30,1.30),(1.299,1.301),(1.298,1.301),(1.295,1.305),
                       (1.29,1.31),(1.28,1.32),(1.27,1.33),(1.26,1.34),(1.25,1.35)):
        states=np.arange(np.searchsorted(axis,left),np.searchsorted(axis,right)+1)
        cases=[a[np.isin(loc[a,2],states)]for a in source]
        for c1,c2 in ((0,0),(1,1),(2,2),(0,1),(1,2),(0,2)):
            union=np.concatenate(cases[c1:c2+1])
            conditions.append((left,right,c1,c2,(c2-c1+1)*len(states),union))
    for v in source:
        t.require((loc[v,2]==lo).sum()==1,'simple fixed point')
    return np.array(rows),conditions


def measures(x,ids):
    table={}
    b=[]
    for j,d in enumerate(t.DS):
        index,raw=ix.read_index(d,('index',))
        _,maps=tm_points.check(d)
        idx=raw['index'][:,ids+len(t.REF)]
        y=np.stack([a[i]for a,i in zip(maps,idx,strict=True)])
        total=y.sum(axis=0)
        total[:,[7,8,10,11]]/=len(y)
        total[:,[9,12]]/=(722,123,8)[j]
        for k,name in enumerate(('micro','fp','tp','inclusive_micro','inclusive_fp',
                                  'strict_micro','strict_fp','AUROC','AP','micro05',
                                  'rounded_AUROC','rounded_AP','rounded_micro05')):
            table[d+'_'+name]=total[:,k] if k>=7 else total[:,k].astype(int)
        slots=x['slots'][ids,j]
        counts=x['counts_'+d][slots]
        for i,name in enumerate(pp.FIELDS):
            table[d+'_'+name]=counts[:,i]
        joint=s.Joint(tm_replay.joint,d,index,tm_replay,index['distinct'])
        bit=np.empty((len(ids),250),np.uint8)
        start=(slots//joint.width)*joint.width
        for first in np.unique(start):
            select=start==first
            tile=joint.tile(int(first))
            local=slots[select]-first
            t.require(np.array_equal(tile['counts'][local],counts[select]),'selected counts')
            bit[select]=tile['mask'][local]
        t.require(np.array_equal(np.unpackbits(bit,axis=1).sum(axis=1),counts[:,0]),'joint mask')
        b.append(bit)
        print('paired',d,len(ids),flush=True)
    return table,np.stack(b,axis=1)


def run(verify):
    ix.install()
    fields=('loc','slots','best24_min','score','offsets','risk_cuts','risk_cut_offsets',
            'cp_levels','cp_bounds',*['counts_'+d for d in t.DS])
    receipt,x=s.read(fields)
    t.require(receipt['digest']==EXPECTED,'P39 joint summary')
    loc,w=x['loc'],x['best24_min']
    z,conditions=windows(x)
    top=np.flatnonzero(w>1100)
    side=np.flatnonzero((w>1000)&(loc[:,1]==7))
    ids=np.unique(np.concatenate([top,z,side,*[a[-1]for a in conditions]]))
    table,mask=measures(x,ids)
    output=[]
    for j,i in enumerate(ids):
        domain=s.point_at(x,int(i))
        detail={k:v[j].item()for k,v in table.items()}
        output.append(dict(position=int(i),distinct_score=int(x['score'][i]),**domain,
                           weakest=int(w[i]),**detail))
    registry={}
    for key,select in (('over55',top),('five',side),('local',z)):
        pick=np.searchsorted(ids,select)
        t.require(np.array_equal(ids[pick],select),'published domain')
        pp.public(END,key,[output[q]for q in pick],verify,registry)
    windows_out=[]
    for left,right,c1,c2,n,full in conditions:
        positions=np.searchsorted(ids,full)
        complete=len(full)==n
        t.require(np.array_equal(ids[positions],full),'window coverage')
        count=np.unpackbits(np.bitwise_and.reduce(mask[positions],axis=0),axis=1).sum(axis=1)
        row=dict(t_min=left,t_max=right,first_cp=t.LEVELS[LEVELS[c1]],last_cp=t.LEVELS[LEVELS[c2]],
                 labels=n,full=len(full),distinct_full=len(np.unique(x['score'][full])),
                 drop_both=int(loc[full,4].sum()),majority=int((w[full]>1000).sum()),
                 min_point=int(w[full].min())if complete else '',
                 min_common=int(count.min())if complete else '')
        row.update({d+'_common':int(count[j]) if complete else '' for j,d in enumerate(t.DS)})
        windows_out.append(row)
    pp.public(END,'local_joint',windows_out,verify,registry)
    partitions=[]
    for kind in ('action','weight','cp','gain'):
        if kind=='cp':
            field=loc[:,0]%15
            options=t.LEVELS
        if kind=='action':
            field=loc[:,1]
            options=[a['arm']for a in receipt['settings']['actions']]
        if kind in ('gain','weight'):
            r=loc[:,0]//15
            field=r%15 if kind=='gain' else r//15
            options=t.GAIN if kind=='gain' else t.WEIGHTS
        for i,item in enumerate(options):
            ix0=np.flatnonzero(field==i)
            values=w[ix0]
            high=ix0[values>1000]
            best=values.max(initial=0)
            partitions.append(dict(axis=kind,label=str(item),ordinal=i,full=len(ix0),over_half=len(high),
                distinct_over_half=len(np.unique(x['score'][high])),drop_both_over_half=int(loc[high,4].sum()),
                above_P37=int((values>1067).sum()),over55=int((values>1100).sum()),peak=int(best),
                first=int(ix0[np.argmax(values)])if len(ix0)else ''))
    pp.public(END,'scope',partitions,verify,registry)
    print('P39 domain',verify,len(ids),len(top),len(side),t.digest(registry),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    t.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    run(parser.parse_args().verify)
