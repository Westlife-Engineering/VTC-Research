"""P26. Scientific summaries for all arms, keeping the reverse and unsuccessful directions."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import numpy as np
from hf_report import (hc,hf,co,install,require,digest,hashfile,load,run_dir,read,PANEL,AUX,SIZE,
             checked_csv,ev,s,pr,p,R,HERE,BUNDLE,OUT,REF,DS,V,M,K,SIGNALS,PAIRS,ARMS,TOL)

SPECS=hf.catalog()
LEFT,RIGHT=hf.IDS.T
BACK=np.asarray([k['reverse']for k in SPECS])
FAMILIES=tuple(dict.fromkeys(hf.family(k)for k in ARMS))
ORIGINS=('raw','all12','spare','omit27','retain26','all12_26','spare_26')
VIS=('AP192','previous','raw','all12','spare','iso','omit27','retain26','all12_26','spare_26')
CUTS=tuple(PANEL.index(k) for k in VIS)
MEASURES=('micro','fp','tp','auc','ap','iso')
SUMMARY=('raw','all12','spare','iso','omit27','spare_iso','retain26','all12_26','spare_26')


def table(name,rows,verify):
    info=checked_csv(OUT/(name+'.csv'),rows,verify)
    require(info['bytes']<5_000_000,'large table '+name)


def family_cov():
    ids=np.arange(len(PAIRS))
    v=np.array([bool(k['p23'])for k in SPECS])
    b=np.array([hf.family(k) for k in ARMS])
    fam={'all':ids,'p23':ids[v],'added':ids[~v]}
    for x in FAMILIES:
        for y in FAMILIES:
            side=(b[LEFT]==x)&(b[RIGHT]==y)
            fam[x+'__'+y]=ids[side]
    require(sum(map(len,list(fam.values())[3:]))==len(ids),'family partition')
    return fam


def levels(rows,columns):
    return [{k:r[k]for k in columns}for r in rows]


def details(d,x,i):
    alarm=x[d+'_counts'][i]
    v=x[d+'_rank'][i]
    fields={d+'_'+k:a for k,a in zip(MEASURES,[*alarm[:3],*v[:3]],strict=True)}
    fields.update({d+'_'+k:a for k,a in zip(co.DESCRIPTION[3:]+co.RANKS[3:],[*alarm[3:],*v[3:]],strict=True)})
    if d!=K:
        h=x[d+'_held'][i]
        fields[d+'_hold']=pr.rs.ok(h).sum()
        for j,k in enumerate(('micro','fp','auc')):
            fields[d+'_worst_'+k]=h[:,j].min()
    return fields


def row_at(sig,z,x,i):
    j=x['line'][i]
    t=x['state'][i]
    spec=SPECS[j]
    info=dict(signal=sig,index=j,arm=spec['arm'],p23=spec['p23'],low=spec['low'],high=spec['high'],
             state=t,rule=x['rule'][i],rules=int(x['rule'][i]).bit_count())
    for k in SUMMARY:
        info[k]=int(x['diagnoses'][i,PANEL.index(k)-2])
    for d in DS:
        info.update(details(d,x,i))
    info['held']=info[V+'_hold']+info[M+'_hold']
    return info


def correspond(sig,z,x,with_all=False):
    # One by-design midpoint for each requested connected component.
    available=x['line'].astype(np.int64)*len(z)+x['state']
    for line,j,a,b in x['segments']:
        if j<2 or not with_all and PANEL[j]not in ORIGINS:
            continue
        lo,hi=z[a-1],z[b]
        t=(lo+hi)/2.
        k=int(np.searchsorted(z,t))
        addr=int(line)*len(z)+k
        index=np.searchsorted(available,addr)
        require(a<=k<=b and available[index]==addr and x['diagnoses'][index,j-2],'interval witness')
        yield dict(group=PANEL[j],first=int(a),last=int(b),left=lo,right=hi,width=hi-lo,
                   states=int(b-a+1),t=t,**row_at(sig,z,x,index))


def witness(mark):
    cases={}
    labels=[]
    for sig in SIGNALS:
        (_,_,z,_,_),x=read(mark,sig)
        for r in correspond(sig,z,x):
            key=(sig,int(r['index']),int(r['state']))
            if key not in cases:
                cases[key]=dict(case=f'HP{len(cases)+1:05d}',**{k:v for k,v in r.items()if k not in
                             ('group','first','last','left','right','width','states')})
            labels.append(dict(case=cases[key]['case'],**{k:r[k]for k in
                   ('signal','arm','group','t','first','last','left','right','width','states')}))
    return list(cases.values()),labels


def by_sig(sig,info,x,verify):
    base,h,z,ix,stat=info
    counts=x['counts']
    summary=x['summary']
    records=[]
    # Every direction, including those that lose against all opponents.
    for i in range(len(SPECS)):
        r=dict(index=i,reverse=BACK[i])
        r.update(zip(AUX,summary[i],strict=True))
        r.update(zip(VIS,counts[i,CUTS],strict=True))
        for k in ('AP192','previous','raw','all12','spare'):
            j=PANEL.index(k)
            r['rev_'+k]=counts[BACK[i],j]
        records.append(r)
    for i in range(0,len(records),30000):
        table('lines/'+sig+'_'+str(i//30000),records[i:i+30000],verify)
    spans=list(correspond(sig,z,x,True))
    table('intervals/'+sig,spans,verify)
    families=[]
    for j in np.flatnonzero(counts[:,2]):
        q=dict(**SPECS[j],signal=sig,reverse_best=summary[BACK[j],0])
        q.update(zip(AUX,summary[j],strict=True))
        for k in VIS:
            idx=PANEL.index(k)
            w=x['width'][j,idx]
            q.update({k:counts[j,idx],k+'_runs':x['runs'][j,idx],k+'_width':w if np.isfinite(w)else None})
        families.append(q)
    omission=[]
    for d in (V,M):
        val=x[d+'_held']
        keep=pr.rs.ok(val)
        for j,product in enumerate(h['meta'][d]['cats']):
            margins=val[:,j]
            affected=~keep[:,j]
            for key in ('raw','all12','spare','iso','retain26','omit27'):
                group=x['diagnoses'][:,PANEL.index(key)-2]
                failure=affected&group
                omission.append(dict(signal=sig,dataset=d,product=product,group=key,total=group.sum(),
                    failed=failure.sum(),alone=(failure&x['diagnoses'][:,PANEL.index('retain26')-2]).sum(),
                    micro=(group&(margins[:,0]<=0)).sum(),fp=(group&(margins[:,1]<0)).sum(),
                    auc=(group&(margins[:,2]<-TOL)).sum()))
    return families,omission


def grouped(signals,stack,runs,part,indices=None):
    cut=np.arange(len(PAIRS))if indices is None else indices
    for k,name in enumerate(PANEL):
        m=stack[:,:,k][:,cut]
        segments=runs[:,:,k][:,cut]
        positive=m>0
        use=positive.any(0)
        lines=cut[use]
        row=dict(signal=signals,family=part,condition=name,directions=len(cut),passed=int(use.sum()),
              low=len(np.unique(LEFT[lines])),high=len(np.unique(RIGHT[lines])),
              reverse=int((positive & (stack[:,:,k][:,BACK[cut]]>0)).sum()),
              lines=int(positive.sum()),runs=int(segments.sum()),states=int(m.sum()))
        row.update({'signals_'+str(j):int((positive.sum(0)==j).sum())for j in range(6)})
        yield row


def comprehensive(mats,verify):
    stack=np.stack([x['counts']for x in mats])
    runs=np.stack([x['runs']for x in mats])
    mask=np.stack([x['control']for x in mats])
    hist=np.stack([x['histogram']for x in mats])
    require(np.all(hist.sum(2)==SIZE)and np.array_equal(hist[:,:,24],stack[:,:,2]),'histogram')
    require(np.array_equal(mask[:,:,REF.index('AP192')],stack[:,:,0]),'AP192 masks')
    require(np.array_equal(hist@np.arange(25),mask.sum(2)),'mask totals')
    aggregate=[]
    family=[]
    controls=[]
    population=[]
    groups=family_cov()
    for j,sig in enumerate((*SIGNALS,'ALL')):
        take=slice(None) if sig=='ALL'else slice(j,j+1)
        by=stack[take]
        pieces=runs[take]
        for label,cut in groups.items():
            rows=list(grouped(sig,by,pieces,label,cut))
            if label=='all':
                aggregate.extend(rows)
            if sig=='ALL' or label in ('p23','added'):
                family.extend(rows)
        for category in ('all','p23','added'):
            subset=groups[category]
            for h,v in enumerate(REF):
                m=mask[take,:,h][:,subset]
                controls.append(dict(signal=sig,family=category,control=v,
                    lines=(m>0).sum(),directions=(m>0).any(0).sum(),states=m.sum()))
            histograms=hist[take][:,subset]
            best=np.maximum.reduce([m['summary'][subset,0] for m in mats[take]])
            for k in range(25):
                m=histograms[:,:,k]
                population.append(dict(signal=sig,family=category,wins=k,states=m.sum(),
                    lines=(m>0).sum(),directions=(m>0).any(0).sum(),best=(best==k).sum()))
    table('summary',aggregate,verify)
    table('pair_families',family,verify)
    table('control',controls,verify)
    table('population',population,verify)
    total=[]
    masks=stack.sum(0)
    for i,name in enumerate(ARMS):
        for side,values in (('low',LEFT),('high',RIGHT)):
            flag=values==i
            out=dict(index=i,endpoint=name,family=hf.family(name),side=side,directions=flag.sum())
            for k in VIS:
                j=PANEL.index(k)
                out.update({k+'_pairs':(masks[flag,j]>0).sum(),k+'_lines':(stack[:,flag,j]>0).sum(),
                       k+'_states':masks[flag,j].sum()})
            total.append(out)
    table('endpoints',total,verify)
    print([(r['condition'],r['states'],r['lines'],r['passed'])for r in aggregate if r['signal']=='ALL'])


def run(verify):
    install()
    mark=hc.check()
    mats=[]
    success=[]
    held=[]
    for sig in SIGNALS:
        info,x=read(mark,sig)
        rows,drop=by_sig(sig,info,x,verify)
        success.extend(rows)
        held.extend(drop)
        mats.append({k:x[k]for k in ('counts','runs','summary','control','histogram')})
    table('successful_lines',success,verify)
    table('product',held,verify)
    comprehensive(mats,verify)
    cases,links=witness(mark)
    table('cases',cases,verify)
    table('origins',links,verify)
    print('midpoints',len(cases),Counter(r['group']for r in links),verify)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args().verify)
