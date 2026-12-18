"""Restore score-resolution contrasts from every P23b state. Count states, intervals and lines separately."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

import precision as p
import precision_run as pr
from precision import (s,scan,w,DS,SIGNALS,REF,install,hashfile,load,run_dir,digest,require,
                       PANEL,OUT,BASE,csv_rows,checked_csv,V,M,K,g,KEYS,ev)
import resilience as rs

NUM={k:i for i,k in enumerate(KEYS)}
COMBO={'official':p.RAW,'strict':p.STRICT,'inclusive':p.INCLUSIVE,
       'official_strict':p.RAW|p.STRICT,'official_inclusive':p.RAW|p.INCLUSIVE,
       'all':p.ALL}
CHECK=('official','strict','inclusive','all')
FLAGS=dict(strict_alarm=1<<4,inclusive_alarm=1<<8,VM_auc=1<<2,K_ap=1<<1)
BITS=tuple(int(k)for k in p.BITS)
POINTS=(('MS0165','CT4060',3.),('MS0165','CT4060',4.),('mean4','CT4152',1.2),
        ('MS0740','CT4197',2.),('MS0165','CT8620',5.698430574384559))
CATEGORIES=('all','grid','grid1','grid2','grid3','grid4','grid5','control')


def table(name,rows,verify):
    meta=checked_csv(OUT/(name+'.csv'),rows,verify)
    require(meta['bytes']<5_000_000,'split large table '+name)
    return meta


def signed(signal,stamp):
    root=run_dir(pr.name(signal))
    rec=load(root/'accepted.json')
    require(rec['config']==hashfile(root/'config.json') and rec['signal']==signal and
            rec['stamp']==stamp and rec['run']==root.name,'run binding')
    axes={}
    for d,h in rec['axes'].items():
        path=root/(d+'.npy')
        require(hashfile(path)==h,'time axis')
        axes[d]=np.load(path)
    grid=axes.pop('joint')
    ix={d:np.searchsorted(z,grid)for d,z in axes.items()}
    return root,rec,grid,axes,ix


def block(root,rec,a,b):
    folder=root/'pieces'/f'{a:05d}'
    require(hashfile(folder/'accepted.json')==rec['pieces'][str(a)],'piece')
    v=load(folder/'accepted.json')
    path=folder/'matched.npz'
    require(v['first']==a and v['stop']==b and v['signal']==rec['signal'] and
          v['stamp']==rec['stamp'] and hashfile(path)==v['sha256'],'archive')
    return np.load(path,allow_pickle=False)


def load_res(signal,panel='expanded'):
    f=rs.WHERE/'accepted.json'
    rec=load(f)
    rel=f'{panel}/{signal}/summary.npy'
    require(hashfile(rs.WHERE/rel)==rec['files'][rel] and
            hashfile(rs.OUTPUT/'intervals.csv')==rec['files']['intervals'],'parent stability')
    return (np.load(rs.WHERE/rel,allow_pickle=False),[r for r in csv_rows(rs.OUTPUT/'intervals.csv')
           if r['signal']==signal and r['panel']==panel])


def criteria(rows):
    return {d:{name:(min if name.endswith('_fp') else max)(float(r[name])for r in rows if r['dataset']==d)
               for name in rows[0] if name not in ('dataset','arm')} for d in DS}


def details(src,limits,ix,row):
    actual={}
    margin={}
    for d in (V,M):
        alarms=src[d+'_alarms'][row,ix[d]]
        score=src[d+'_rank'][row,ix[d]]
        for j,name in enumerate(p.ALERT):
            for k,why in enumerate(('micro','fp')):
                id=name+'_'+why
                key=d+'_'+id
                val=alarms[:,2*j+k]
                actual[key]=val
                margin[key]=(val-limits[d][id])*(1 if k==0 else -1)
        for j,name in enumerate(p.RANK):
            key=d+'_'+name+'_auc'
            val=score[:,j]
            actual[key]=val
            margin[key]=val-limits[d][name+'_auc']
    k=src[K+'_rank'][row,ix[K]]
    for i,name in enumerate(p.RANK):
        key='KSDD2_'+name+'_ap'
        actual[key]=k[:,i]
        margin[key]=k[:,i]-limits[K][name+'_ap']
    return actual,margin


def ranges(lo,hi,flags,tag):
    ok=(flags&tag)==tag
    if not ok.any():
        return []
    v=ok.astype(np.int8)
    m=np.diff(v,prepend=np.int8(0),append=np.int8(0))
    return list(zip(lo[m[:-1]>0],hi[m[1:]<0],strict=True))


def families(k):
    r=g.PROBES[k]
    return ('all','grid','grid'+str(r['n_changed'])) if r['group']=='grid' else ('all','control')


def report(signal,stamp,limits,verify):
    root,rec,grid,axes,ix=signed(signal,stamp)
    rsv,prior=load_res(signal)
    parents=defaultdict(list)
    for v in prior:
        parents[v['arm']].append(v)
    stats={k:np.zeros((len(PANEL),4096),np.int64) for k in CATEGORIES}
    collect=[]
    endpoints=[]
    coverage=[]
    typed=[]
    examples=[]
    count=len(grid)
    old=csv_rows(w.OUT/'grid'/(signal+'.csv'))
    require(len(old)==len(KEYS),'P23 old lines')
    for a,b in scan.chunks():
        with block(root,rec,a,b)as store:
            start=store['joint_first']
            values=store['joint_values']
            stop=np.r_[start[1:],(b-a)*count]
            width=stop-start
            loc=np.searchsorted(start,np.arange(b-a)*count)
            require(np.array_equal(start[loc],np.arange(b-a)*count),'missing line')
            require(np.array_equal(values==p.ALL,(values&p.BOTH)==p.BOTH),'factorization')
            prev=None
            for idx in range(a,b):
                j=idx-a
                k=KEYS[idx]
                span=slice(loc[j],loc[j+1] if j+1<len(loc) else None)
                nn=width[span]
                flag=values[span]
                lo=start[span]-j*count
                hi=stop[span]-j*count
                require(nn.sum()==count and lo[0]==0 and hi[-1]==count,'arm totals')
                oldrow=old[idx]
                require(oldrow['arm']==k,'P23 order')
                item={key:oldrow[key]for key in ('signal','arm','group','low','high','axis','n_changed')}
                for r,panel in enumerate(PANEL):
                    f=flag[:,r]
                    for key,tag in COMBO.items():
                        item[panel+'_'+key]=int(nn[(f&tag)==tag].sum())
                    require(item[panel+'_official']==int(oldrow[panel+'_states']),'official total')
                    for family in families(k):
                        np.add.at(stats[family][r],f,nn)
                f=flag[:,-1]
                for q,tag in enumerate(BITS):
                    item['r'+str(q)]=int(nn[(f&tag)!=0].sum())
                actual=None
                for rule in CHECK:
                    tag=COMBO[rule]
                    intervals=ranges(lo,hi,f,tag)
                    require(sum(y-x for x,y in intervals)==item['expanded_'+rule],'intervals')
                    if rule=='official':
                        require(len(intervals)==len(parents[k]),'prior intervals')
                    for c,(x,y) in enumerate(intervals):
                        left,right,length=ev.interval(grid,x,y)
                        near=np.searchsorted(grid,(left+right)/2.) if np.isfinite(length) else (x+y-1)//2
                        row=dict(signal=signal,arm=k,rule=rule,first=x,last=y-1,states=y-x,
                                 left=left,right=right,width=length,mid_index=near)
                        require(x<=near<y and (rule!='all' or np.isfinite(length)),'midpoint')
                        endpoints.append(row)
                        if rule not in ('official','all'):
                            continue
                        if actual is None:
                            if prev is None:
                                prev={d+'_'+v:store[d+'_'+v] for d in DS for v in
                                      (('alarms','rank') if d!=K else ('rank',))}
                            actual,margins=details(prev,limits,ix,j)
                            raw=np.repeat(f,nn)
                        if rule=='official':
                            found=parents[k][c]
                            beg=int(found['start'])
                            require(int(found['first'])==x and int(found['last'])==y-1,'prior position')
                            data=rsv[beg:beg+y-x]
                            for name,key in (('VM','VisA_original_micro'),('VF','VisA_original_fp'),
                                     ('VR','VisA_original_auc'),('MM','MVTec_original_micro'),
                                     ('MF','MVTec_original_fp'),('MR','MVTec_original_auc'),('KAP','KSDD2_original_ap')):
                                require(np.allclose(data[:,rs.FIELDS.index(name)],margins[key][x:y],
                                              atol=1e-12,rtol=0),'margin check '+name)
                            active=raw[x:y]
                            ok=np.array([((active&mask)!=0) for mask in FLAGS.values()])
                            pattern=(~ok).T@np.array([1,2,4,8])
                            pass12=active==p.ALL
                            passes=data[:,7]+data[:,8]
                            sync=data[:,15]>0
                            iso=data[:,17]>0
                            require(np.array_equal(pattern==0,pass12) and
                                    np.array_equal(sync,ok[0]&ok[1]),'stability identity')
                            out=dict(**row,source=found['row'],strict=((active&p.STRICT)!=0).sum(),
                               inclusive=((active&p.INCLUSIVE)!=0).sum(),sync=sync.sum(),all12=pass12.sum(),
                               all12_iso=(pass12&iso).sum(),all12_iso26=(pass12&iso&(passes>=26)).sum(),
                               all12_V_full=(pass12&(data[:,7]==12)).sum(),all12_M_full=(pass12&(data[:,8]==15)).sum(),
                               best_omit=int(passes[pass12].max())if pass12.any()else '')
                            out.update({'fail_'+str(j):int(n)for j,n in enumerate(np.bincount(pattern,minlength=16))})
                            coverage.append(out)
                        else:
                            anchor=next(z for z in parents[k] if int(z['first'])<=x and int(z['last'])>=y-1)
                            u=int(anchor['start'])+x-int(anchor['first'])
                            info=rsv[u:u+y-x]
                            row2=dict(**row,source=anchor['row'],low=oldrow['low'],high=oldrow['high'],
                                 t=(left+right)/2.,same_fpr=info[:,17].sum(),
                                 omit_min=np.min(info[:,7:9].sum(1)),omit_max=np.max(info[:,7:9].sum(1)))
                            for col,item0 in actual.items():
                                row2[col]=item0[near]
                                row2['min_'+col]=margins[col][x:y].min()
                            typed.append(row2)
                if actual is not None:
                    for sig,key,t in POINTS:
                        if (signal,k)==(sig,key):
                            j0=np.searchsorted(grid,t)
                            examples.append(dict(signal=signal,arm=k,t=t,mask=int(raw[j0]),
                              **{m:v[j0] for m,v in actual.items()}))
                collect.append(item)
    prefix='lines/'+signal
    table(prefix,collect,verify)
    table('intervals/'+signal,endpoints,verify)
    report_stats=[]
    for family,hist in stats.items():
        for i,panel in enumerate(PANEL):
            for n in np.flatnonzero(hist[i]):
                report_stats.append(dict(signal=signal,family=family,panel=panel,pattern=int(n),states=int(hist[i,n])))
    table('histograms/'+signal,report_stats,verify)
    print('review',signal,len(collect),len(endpoints),len(coverage),len(typed),flush=True)
    return coverage,typed,examples

def aggregate(verify):
    lines=[r for k in SIGNALS for r in csv_rows(OUT/'lines'/(k+'.csv'))]
    counts=[r for k in SIGNALS for r in csv_rows(OUT/'histograms'/(k+'.csv'))]
    runs=[r for k in SIGNALS for r in csv_rows(OUT/'intervals'/(k+'.csv'))]
    require(len(lines)==44320,'lines')
    area=defaultdict(lambda: np.zeros(4096,np.int64))
    for r in counts:
        for sig in ('all',r['signal']):
            area[(r['family'],sig,r['panel'])][int(r['pattern'])]+=int(r['states'])
    rows=[]
    q=np.arange(4096)
    for (family,signal,panel),arr in area.items():
        for i,rule in enumerate(p.RULES):
            z=q&BITS[i]!=0
            got=q&1!=0
            record=dict(family=family,signal=signal,panel=panel,index=i,rule=rule,n=arr.sum(),
                   success=arr[z].sum(),retained=arr[z&got].sum(),lost=arr[~z&got].sum(),
                   gained=arr[z&~got].sum())
            rows.append(record)
    table('sensitivity',rows,verify)
    compact=[]
    for panel in PANEL:
        for rule in COMBO:
            for k in ('all',*SIGNALS):
                col=panel+'_'+rule
                picked=[v for v in lines if int(v[col]) and k in ('all',v['signal'])]
                winners=set(v['arm']for v in picked)
                entries=[v for v in runs if k in ('all',v['signal']) and v['rule']==rule]
                valid=panel=='expanded' and rule in CHECK
                value=sum(int(v[col])for v in picked)
                if valid:
                    require(sum(int(r['states']) for r in entries)==value,'interval denominator')
                compact.append(dict(panel=panel,signal=k,rule=rule,states=value,lines=len(picked),
                    pairs=len(winners),grid=sum(v['group']=='grid'for v in picked),
                    controls=sum(v['group']!='grid'for v in picked),
                    lambda_alone=sum(v['axis']=='lambda'for v in picked),
                    intervals=len(entries) if valid else '',
                    max_width=max([float(v['width']) for v in entries]+[0.]) if valid else ''))
    table('coverage',compact,verify)
    group=defaultdict(list)
    for r in lines:
        group[r['arm']].append(r)
    selected=[]
    for k,series in group.items():
        require(len(series)==5,'signal rows')
        v=series[0]
        item={n:v[n] for n in ('arm','group','low','high','axis','n_changed')}
        for rule in CHECK:
            z=[w['signal'] for w in series if int(w['expanded_'+rule])]
            item[rule]='|'.join(z)
            item[rule+'_count']=len(z)
        if any(item[r]for r in CHECK):
            selected.append(item)
    table('directions',selected,verify)
    require(sum(int(r['states'])for r in compact if r['panel']=='expanded' and r['signal']=='all'
          and r['rule']=='official')==81279,'P23 denominator')


def main(verify):
    install()
    stamp=pr.check()
    controls=csv_rows(OUT/'controls.csv')
    refs=criteria(controls)
    table('envelope',[dict(dataset=k,**v) for k,v in refs.items()],verify)
    data=[report(signal,stamp,refs,verify) for signal in SIGNALS]
    for k,rows in zip(('retention','robust','points'),zip(*data,strict=True),strict=True):
        table(k,[r for row in rows for r in row],verify)
    aggregate(verify)
    print('done',verify,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    main(ap.parse_args().verify)

