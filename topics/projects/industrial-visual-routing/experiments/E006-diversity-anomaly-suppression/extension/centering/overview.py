"""P21. Inspect all directions and separate pre-specified families from outcome-conditioned subsets."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import numpy as np

import center_stats as st
from center_stats import (s,cr,ROOT,hashfile,require,load,csv_rows,METRICS,CONTRASTS,KINDS,
                          INTERVAL,RAW,OMISSION_ARMS,REFERENCES)

P=s.POLICY
F=s.FIELDS
I={k:i for i,k in enumerate(F)}
DS=s.DS
OUT=s.OUT/'overview'
FOCUS=('CT4144','CT4153','CT4234','CT4411','CT4515','CT4530',
       'SC1497','SC1769','SC1821','SC2083')
PAIRED=tuple(dict.fromkeys(k for a in FOCUS for k in (a,s.reverse(a))))
SIGN=np.array([1,-1,1,1,1,1])[:,None]
OVER={v:k for k,v in s.OVERLAP.items()}
REV=np.array([I.get(s.reverse(k),-1) for k in F])
FAMILIES=('grid','scale')


def checked(d,stamp):
    root=st.OUT/d
    info=load(root/'accepted.json')
    a=info['axes']
    require(tuple(a['switch'])==F and tuple(a['column'])==s.columns(d)
        and tuple(a['control'])==s.REF and tuple(a['metric'])==METRICS
        and tuple(a['kind'])==KINDS and tuple(a['contrast'])==CONTRASTS
        and tuple(a['normal_measure'])==st.NORMAL and tuple(a['reference'])==REFERENCES
        and tuple(a['omission_arm'])==OMISSION_ARMS and tuple(a['interval'])==INTERVAL
        and info['stamp']==stamp,'receipt')
    arrays={}
    for k,r in info['arrays'].items():
        path=ROOT/r['path']
        require(hashfile(path)==r['sha256'] and path.name==k,'array '+k)
        v=np.load(path,mmap_mode='r',allow_pickle=False)
        require(list(v.shape)==r['shape'],'array dimensions')
        arrays[path.stem]=v
    for k,r in info['tables'].items():
        require(hashfile(root/k)==r['sha256'],'table '+k)
    w=[r for path in sorted(root.glob('wins_*.csv')) for r in csv_rows(path)]
    require([r['arm'] for r in w]==list(F),'ordering')
    arrays.update(axes=a,masks=np.array([[int(c) for c in r['mask']]for r in w],bool),
                  joint=np.array([[int(c) for c in r['p22_joint_mask']]for r in w],bool))
    return arrays


def groups():
    out=defaultdict(list)
    for i,(k,r) in enumerate(P.items()):
        out['full'].append(i)
        if k in s.g.PROBES:
            out['P4'].append(i)
            if r['family']=='grid':
                out['P4.grid'].append(i)
                out['P4.n'+str(r['changes'])].append(i)
                out['P4.'+r['axis']].append(i)
            else:
                out['P4.boundary'].append(i)
                out['P4.boundary.'+r['family']].append(i)
    for k,r in s.a.SWITCHES.items():
        i=I[s.OVERLAP.get(k,k)]
        out['P8'].append(i)
        out['P8.'+r['gate']].append(i)
        out['P8.'+r['gate']+'.'+r['axis']].append(i)
    require([len(out[k])for k in ('full','P4','P4.grid','P4.boundary','P8')]==[11186,8864,8010,854,2356]
          and all(len(a)==len(set(a)) for a in out.values()),'groups')
    return {k:np.array(v)for k,v in out.items()}


def clean(z):
    return float(z) if np.isfinite(z) else ''


def pairs():
    h=(REV>np.arange(len(F)))
    l=np.flatnonzero(h)
    r=REV[l]
    require(len(l)==5381 and (REV[r]==l).all() and (REV<0).sum()==424,'pair coverage')
    return l,r


def win(d,x,y):
    if d=='KSDD2':
        return x[4]>y[4]
    return (x[0]>y[0])&(x[1]<=y[1])&(x[3]>=y[3]-1e-14)


def orientation(info,g,verify):
    """Prefer direction with positive KSDD2 reference shift. No test score enters this choice."""
    l,r=pairs()
    z=info['KSDD2']['normal_points'][0]
    require(np.allclose(z[l]+z[r],0,atol=1e-14,rtol=0),'mean not antisymmetric')
    sign=np.sign(z[l])
    v=np.where(sign>=0,l,r)
    w=np.where(sign>=0,r,l)
    source=[dict(first=F[i],second=F[j],K_mean=z[i],chosen=F[v[m]] if sign[m] else '')
            for m,(i,j) in enumerate(zip(l,r,strict=True))]
    summaries=[]
    for d,b in info.items():
        u=b['switch_columns'][:,KINDS.index('W')]
        x=b['points'][:,u[v]]
        y=b['points'][:,u[w]]
        yes,no=win(d,x,y),win(d,y,x)
        delta=(x-y)*SIGN
        mean=b['normal_points'][0,v]
        p95=b['normal_points'][1,v]
        require(not np.any(yes&no),'mutual dominance')
        for m,rec in enumerate(source):
            rec[d+'_mean']=clean(mean[m]) if sign[m] else ''
            rec[d+'_p95']=clean(p95[m]) if sign[m] else ''
            rec[d+'_win']=int(yes[m])-int(no[m]) if sign[m] else ''
            for j,k in enumerate(METRICS):
                rec[d+'_'+k]=delta[j,m] if sign[m] else ''
        for fam,idx in g.items():
            if fam.startswith('P4.boundary.'):
                continue  # AP_to_host and host_to_AP are direction-specific, pooled in P4.boundary.
            m=np.isin(l,idx)
            require(np.array_equal(m,np.isin(r,idx)),'direction pair outside family '+fam)
            if not m.any():
                continue
            for eps in (0.,1.e-6):
                h=m&(np.abs(z[l])>eps)
                record=dict(dataset=d,group=fam,K_epsilon=eps,pairs=int(m.sum()),assigned=int(h.sum()),
                    wins=int(yes[h].sum()),losses=int(no[h].sum()),incomparable_or_tied=int((~(yes|no)&h).sum()),
                    observed=int(np.isfinite(mean[h]).sum()),positive_mean=int((mean[h]>0).sum()),
                    positive_q95=int((p95[h]>0).sum()))
                for j,k in enumerate(METRICS):
                    vals=delta[j,h]
                    record[k+'_gains']=int((vals>0).sum())
                    record[k+'_losses']=int((vals<0).sum())
                    record[k+'_mean']=vals.mean() if vals.size else ''
                summaries.append(record)
    for i in range(0,len(source),2000):
        s.checked_csv(OUT/('directions_%02d.csv'%(i//2000)),source[i:i+2000],verify)
    s.checked_csv(OUT/'prediction.csv',summaries,verify)


def eval_status(info,g,verify):
    joint=np.logical_and.reduce([b['masks'] for b in info.values()])
    require(all(np.array_equal(joint,b['joint']) for b in info.values()),'independent mask')
    ap=s.REF.index('AP192')
    status={'all':np.ones(len(F),bool),'AP192':joint[:,ap],'previous':joint[:,:12].all(1),
            'expanded':joint.all(1)}
    raw=np.stack([b['full_wins'] for b in info.values()])
    require(np.array_equal((raw[:,:,0,1]==1).all(0),joint[:,ap]),'AP192 mismatch')
    valid=(raw>=0).all(axis=(0,2,3))
    require(valid.sum()==11174,'missing')
    rows=[]
    for gr,idx in g.items():
        for label,hit in status.items():
            if not hit.any() and gr!='full':
                continue
            m=idx[hit[idx]]
            if not len(m) and label!='expanded':
                continue
            h=m[valid[m]]
            row=dict(group=gr,condition=label,n=len(m),defined=len(h),all24=joint[m].all(1).sum())
            for i,k in enumerate(OMISSION_ARMS):
                for j,q in enumerate(REFERENCES):
                    row[k+'_'+q]=int((raw[:,h,i,j]==1).all(0).sum())
            rows.append(row)
    s.checked_csv(OUT/'joint.csv',rows,verify)
    inventory=[]
    for i,k in enumerate(F):
        aux=k if k in s.a.SWITCHES else OVER.get(k)
        a=s.a.SWITCHES[aux] if aux else {}
        row=dict(**P[k],reverse=s.reverse(k) or '',p8=aux or '',p8_axis=a.get('axis',''),
                 start=a.get('low_value',''),end=a.get('high_value',''),both_available=int(valid[i]),
                 all_mask=''.join(str(int(a)) for a in joint[i]),wins=int(joint[i].sum()))
        for d,b in info.items():
            mean,p95,vol=b['normal_points'][:,i]
            row.update({d+'_mean':clean(mean),d+'_p95':clean(p95),d+'_std':clean(vol)})
        inventory.append(row)
    s.checked_csv(OUT/'switches.csv',inventory,verify)
    return status

def aggregates(d,b,g,status,verify):
    g=dict(g)
    for k,v in status.items():
        if k!='all' and v.any():
            g['selected.'+k]=np.flatnonzero(v)
    f,h,j=b['full_wins'],b['omit_wins'],b['contrasts']
    mean=b['normal_points'][0]
    usable=np.isfinite(mean)
    want=METRICS.index('ap' if d=='KSDD2' else 'micro_tp')
    families=[]
    counts=[]
    for group,idx in g.items():
        m=idx[usable[idx]]
        if not len(m):
            continue
        rec=dict(dataset=d,group=group,n=len(idx),valid=len(m),mean=np.mean(mean[m]),
                 positive=int((mean[m]>0).sum()),negative=int((mean[m]<0).sum()),
                 W_wins24=b['masks'][idx].all(1).sum())
        for i,k in enumerate(OMISSION_ARMS):
            for a,u in enumerate(REFERENCES):
                w=f[m,i,a]==1
                rec[k+'_'+u]=int(w.sum())
                rec[k+'_'+u+'_all_omit']=int((w&(h[:,m,i,a]==1).all(0)).sum()) if len(h) else ''
        counts.append(rec)
        for side,q in (('all',m),('pos',m[mean[m]>0]),('neg',m[mean[m]<0])):
            if not len(q):
                continue
            for a,u in enumerate(METRICS):
                sign=SIGN[a,0]
                x=j[a][:,q,:]*sign
                row=dict(dataset=d,metric=u,group=group,side=side,n=len(q))
                for i,k in enumerate(CONTRASTS):
                    val=x[i,:,0]
                    row[k]=val.mean()
                    row[k+'_gain']=(val>0).sum()
                    row[k+'_loss']=(val<0).sum()
                    row[k+'_joint_gain']=(x[i,:,3 if sign>0 else 4]>0).sum()
                    row[k+'_joint_loss']=(x[i,:,4 if sign>0 else 3]<0).sum()
                families.append(row)
    s.checked_csv(OUT/(d+'_counts.csv'),counts,verify)
    s.checked_csv(OUT/(d+'_decomposition.csv'),families,verify)
    cuts=[]
    impacts=[]
    for p,cat in enumerate(b['axes']['omitted_product']):
        for k,m in g.items():
            if k.startswith('P') and k not in ('P4.grid','P4.boundary','P8'):
                continue
            m=m[usable[m]]
            for i,a in enumerate(OMISSION_ARMS):
                for t,r in enumerate(REFERENCES):
                    base=f[m,i,t]==1
                    omit=h[p,m,i,t]==1
                    impacts.append(dict(product=cat,group=k,n=len(m),arm=a,reference=r,full=base.sum(),
                         omitted=omit.sum(),lost=(base&~omit).sum(),gained=(~base&omit).sum()))
        for k in PAIRED:
            i=I[k]
            ix=b['switch_columns'][i]
            row=dict(arm=k,category=cat,normal_mean=b['normal_products'][p,6,i],
                     normal_p95=b['normal_products'][p,7,i])
            for z,a in enumerate(KINDS):
                at=ix[z]
                row.update({a+'_cut':b['cuts'][p,at],a+'_micro':b['products'][p,0,at],
                     a+'_fp':b['products'][p,1,at],a+'_auc':b['products'][p,5,at]})
                for t,q in enumerate(REFERENCES):
                    if a in OMISSION_ARMS:
                        row[a+'_'+q+'_omit']=int(h[p,i,OMISSION_ARMS.index(a),t])
            cuts.append(row)
    if impacts:
        s.checked_csv(OUT/(d+'_omitted.csv'),impacts,verify)
        s.checked_csv(OUT/(d+'_focus_products.csv'),cuts,verify)
    focus=[]
    for k in PAIRED:
        i=I[k]
        for a,u in enumerate(METRICS):
            row=dict(dataset=d,arm=k,reverse=s.reverse(k),metric=u,primary=int(a==want),mean=mean[i],
                     p95=b['normal_points'][1,i],std=b['normal_points'][2,i])
            row.update(dict(zip(KINDS,b['points'][a,b['switch_columns'][i]],strict=True)))
            for c,l in enumerate(CONTRASTS):
                for m,q in enumerate(INTERVAL):
                    row[l+'_'+q]=j[a,c,i,m]
            focus.append(row)
    s.checked_csv(OUT/(d+'_focus.csv'),focus,verify)


def high_side(d,b,prev,verify):
    """On the actual high side, compare full shifts and within-product residuals on identical images."""
    q,score,w,gate,_=s.hosts('test',d,prev)
    lab=np.array([0 if not y['gold'] else 1 if y.get('micro',False) else 2 for y in q])
    prod=np.array([y['category'] for y in q])
    cats=b['axes']['product']
    rows=[]
    order=np.array([cats.index(c) for c in prod])
    delta=b['normal_products'][:,6,:]
    sample=b['switch_columns']
    summary=[]
    for factor,k in enumerate(s.a.GATES):
        active=gate[:,factor].astype(bool)
        columns=np.flatnonzero(s.GATE==factor)
        for n,group in enumerate(('normal','micro','other')):
            idx=np.flatnonzero(active&(lab==n))
            low=np.array(s.NAMES['low'][columns])
            high=np.array(s.NAMES['high'][columns])
            require(np.array_equal(score[np.ix_(idx,high)],w[np.ix_(idx,columns)]),'high side')
            t=score[np.ix_(idx,high)]-score[np.ix_(idx,low)]
            dist=delta[np.ix_(order[idx],columns)]
            for j,i in enumerate(columns):
                key=F[i]
                if key not in PAIRED:
                    continue
                l,u=sample[i,:2]
                thr=b['cuts'][order[idx]]
                old=score[idx,low[j]]>thr[:,l]
                new=score[idx,high[j]]>thr[:,u]
                a=dict(dataset=d,arm=key,gate=k,population=group,n=len(idx),
                    gains=int((new&~old).sum()),losses=int((old&~new).sum()),
                    score_up=int((t[:,j]>0).sum()),score_down=int((t[:,j]<0).sum()))
                for z,y in [('observed',t[:,j]),('predicted',dist[:,j]),('remainder',t[:,j]-dist[:,j])]:
                    a[z]=y.mean() if len(idx) else ''
                rows.append(a)
            if not len(idx):
                continue
            for branch,name in ((slice(None),'all'),(np.isin(columns,[I[x] for x in PAIRED]),'focus')):
                values=t[:,branch]
                predict=dist[:,branch]
                keep=np.isfinite(predict).all(0)
                if not keep.any():
                    continue
                summary.append(dict(dataset=d,gate=k,population=group,subset=name,n=len(idx),
                    arms=int(keep.sum()),positive_predictions=int((predict[:,keep].mean(0)>0).sum()),
                    paired_mean_error=np.abs(values[:,keep].mean(0)-predict[:,keep].mean(0)).mean(),
                    mean_zero_error=np.abs(values[:,keep].mean(0)).mean()))
    s.checked_csv(OUT/(d+'_high.csv'),rows,verify)
    s.checked_csv(OUT/(d+'_high_error.csv'),summary,verify)


def run(verify):
    s.install()
    stamp=cr.check()
    prev=cr.prior()
    data={d:checked(d,stamp)for d in DS}
    print('all signed',stamp,flush=True)
    g=groups()
    orientation(data,g,verify)
    choices=eval_status(data,g,verify)
    for d in DS:
        aggregates(d,data[d],g,choices,verify)
        high_side(d,data[d],prev,verify)
        print('checked',d,verify,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)

