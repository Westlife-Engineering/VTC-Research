"""P26. Paired recovery, leave-one-product effects and conditional preferences."""
from argparse import ArgumentParser
import numpy as np
import hf_decompose as hd
from hf_decompose import (OUT,run_dir,install,check,load,hashfile,DS,V,M,K,require,sm,sr,
    pub,DEN,TOL,REF,p,ev)
from hf_inputs import csv_rows
from hf_publish import table

REGIONS=('LL','LH','HL','HH')
ORIENTATION=('forward','reverse')
W=sr.W
Bm=sr.Bm


def receive():
    stamp=check()
    root=run_dir(hd.TAG)
    rec=load(root/'accepted.json')
    require(rec['stamp']==stamp and rec['run']==root.name and rec['config']==hashfile(root/'config.json')
          and rec['totals']==hashfile(root/'totals.npz'),'summary receipt')
    with np.load(root/'totals.npz',allow_pickle=False)as f:
        totals={k:f[k]for k in f.files if k not in ('ks_omit',)}
    raw=[]
    meta=[]
    for i,h in enumerate(rec['pieces']):
        path=hd.checked(root,i,h)
        meta.append(load(path/'order.json'))
        with np.load(path/'effects.npz',allow_pickle=False)as f:
            raw.append({k:f[k]for k in ('observed','within','pair','direct_alarms')})
    return totals,meta,{k:np.stack([r[k]for r in raw])for k in raw[0]}


def regions(pair):
    # Contributions partition total AUROC by positive side followed by negative side.
    base=pair.sum((-2,-1),dtype=np.int64)
    n=base.sum((-2,-1))
    w=(np.arange(3)[None,:]-np.arange(3)[:,None])/2
    part=(pair*w).sum((-2,-1))/n[...,None,None]
    return part.reshape(*n.shape,4)


def read_groups(rows):
    key={r['case']:i for i,r in enumerate(rows)}
    out={'every':np.arange(len(rows))}
    links=csv_rows(OUT/'origins.csv')
    for k in pub.ORIGINS:
        ids=np.asarray([key[r['case']]for r in links if r['group']==k])
        out[k]=ids
    return out


def product_view(dataset,data,meta,x,rows,verify):
    d=DS.index(dataset)
    take=x['product_dataset']==d
    names=[r['product']for r,u in zip(meta,take,strict=True)if u]
    p=data['observed'][take]
    idx=x['eligible']
    regional=regions(data['pair'][take])
    require(np.allclose(regional.sum(-1),p[...,W,3]-p[...,0,3],atol=TOL,rtol=0),'AUROC change')
    pair=regional.mean(0)
    within=data['within'][take]
    alarms=data['direct_alarms'][take]
    iso=p[...,W,5]-p[...,Bm,5]
    denominators=x['product_micro'][take]
    require(denominators.sum()==DEN[dataset],'micro counts')
    delta=iso.sum(0)/DEN[dataset]
    require(np.allclose(delta,x['pooled_observed'][d,...,W,5]-x['pooled_observed'][d,...,Bm,5],
               rtol=0,atol=TOL),'same FPR')
    drop=None
    if dataset!=K:
        drop=(iso.sum(0)-iso)/(DEN[dataset]-denominators[:,None,None,None])
        effects=[]
        for j,i in enumerate(idx):
            a=dict(case=rows[i]['case'],gain=delta[j,0,0],worst=drop[:,j,0,0].min(),
                     worst_product=names[drop[:,j,0,0].argmin()],retained=(drop[:,j,0,0]>TOL).sum())
            for h,code in enumerate(names):
                a[code+'_extra']=iso[h,j,0,0]
                a[code+'_remaining']=drop[h,j,0,0]
            effects.append(a)
        table('recheck/'+dataset+'_position',effects,verify)
    trade=[]
    for dcode in range(2):
        a=alarms[:,:,dcode,0]
        before=a[...,2]+a[...,3]
        after=a[...,1]+a[...,3]
        require((after[:,:,0]==after[:,:,1]).all(),'alarm transition')
        for j,name in enumerate(('L','AP192')):
            transfer=a[:,:,j].sum((0,2))
            for k,label in enumerate(('normal','micro','other')):
                for i,q in enumerate(transfer[:,k]):
                    trade.append(dict(case=rows[i]['case'],direction=ORIENTATION[dcode],method=name,truth=label,
                              neither=q[0],gained=q[1],lost=q[2],both=q[3]))
            require(np.array_equal((after[:,:,j,:,1].sum((0,2))),x['direct'][d,:,dcode,0,0]) and
                    np.array_equal(after[:,:,j,:,0].sum((0,2)),x['direct'][d,:,dcode,0,1]),'micro transitions')
    table('recheck/'+dataset+'_transitions',trade,verify)
    values=[]
    for j,i in enumerate(idx):
        r=dict(case=rows[i]['case'],**dict(zip(REGIONS,pair[j,0,0],strict=True)))
        for k,band in enumerate(('low','high')):
            for h,metric in enumerate(('auc','ap')):
                y=within[:,j,0,0,k,k,h]-within[:,j,0,0,k,1-k,h]
                t=np.isfinite(y)
                r[band+'_'+metric+'_n']=t.sum()
                r[band+'_'+metric]=np.mean(y[t])if t.any()else None
        r.update(iso_gain=delta[j,0,0],bm_auc=x['pooled_observed'][d,j,0,0,Bm,3],
             actual_auc=x['pooled_observed'][d,j,0,0,W,3])
        values.append(r)
    table('recheck/'+dataset+'_region',values,verify)
    return pair,delta,drop


def summarize(rows,groups,x,res,verify):
    ix=x['eligible']
    by={int(i):j for j,i in enumerate(ix)}
    rules=x['direct_rules']
    wins=x['readout_wins']
    a=x['pooled_observed']
    preference=x['ks_preference']
    extreme=x['ks_omit_extrema']
    stage=x['ks_stage']
    omit=x['omit_ok']
    gain=np.stack([res[k][1] for k in (V,M)])
    left=np.stack([res[k][2].min(0) for k in (V,M)])
    prefer=(gain>TOL).all(0)
    retained=prefer&(left>TOL).all(0)
    table_rows=[]
    all_readouts=[]
    focal=[]
    for i,row in enumerate(rows):
        for d,direction in enumerate(ORIENTATION):
            r={k:row[k]for k in ('case','arm','signal','t','low','high')}
            r.update(direction=direction,center_available=int(i in by),wins=rules[i,d,0].sum(),
             mask=ev.string(rules[i,d,0]@ev.BITS),rules=rules[i,d].all(-1).sum(),held_forward=row['held'])
            for h,ds in enumerate(DS):
                r.update(zip((ds+'_'+k for k in pub.MEASURES),x['direct'][h,i,d,0],strict=True))
            r.update(zip(hd.am.STAGES,stage[i,d].astype(int),strict=True))
            for side,name in enumerate(('low','high')):
                for w,metric in enumerate(('ap','auc')):
                    field=name+'_'+metric
                    r[field]=preference[i,d,0,side,w]
                    r[field+'_merged']=preference[i,d,1,side,w]
                    r[field+'_worst']=extreme[i,d,:,side,w,0].min()
                    r[field+'_index']=x['ks_omit_extrema_index'][i,d,0,side,w,0]
            if i in by:
                j=by[i]
                r.update(bm_wins=wins[j,d,0,Bm].sum(),K_ap_over_Bm=a[2,j,d,0,W,4]-a[2,j,d,0,Bm,4],
                    K_ap_over_L=a[2,j,d,0,W,4]-a[2,j,d,0,0,4],K_ap_over_U=a[2,j,d,0,W,4]-a[2,j,d,0,1,4],
                    V_gain=gain[0,j,d,0],M_gain=gain[1,j,d,0],V_worst=left[0,j,d,0],M_worst=left[1,j,d,0],
                    iso_gain=int(prefer[j,d,0]),iso_retained=int(retained[j,d,0]))
                for code,name in enumerate(sm.METHODS):
                    item=dict(case=row['case'],direction=direction,method=name,wins=wins[j,d,0,code].sum(),
                         rules=wins[j,d,:,code].all(1).sum(),held=omit[:27,j,d,0,code].sum())
                    for h,dataset in enumerate(DS):
                        item.update(zip((dataset+'_'+k for k in pub.MEASURES),
                             a[h,j,d,0,code],strict=True))
                    all_readouts.append(item)
                if not d and stage[i,d,-1] and prefer[j,d,0] and r['rules']==12:
                    focal.append(r)
            table_rows.append(r)
    table('recheck/point',table_rows,verify)
    table('recheck/complement',focal,verify)
    for k in range(0,len(all_readouts),8000):
        table('recheck/comparison_'+str(k//8000),all_readouts[k:k+8000],verify)
    records=[]
    mechanism=[]
    rank=[]
    for label,keys in groups.items():
        z=np.array([by[i]for i in keys if i in by])
        for d,direction in enumerate(ORIENTATION):
            b=stage[ix[z],d]
            q=prefer[z,d,0]
            best=retained[z,d,0]
            kd=(a[2,z,d,:,W,4]-a[2,z,d,:,Bm,4]>TOL)
            t=stage[keys,d]
            records.append(dict(group=label,direction=direction,points=len(keys),all24=rules[keys,d,0].all(1).sum(),
                 all12=rules[keys,d].all((1,2)).sum(),both_sides=t[:,0].sum(),high_ap=t[:,1].sum(),
                 full_delete=t[:,2].sum(),centers=len(z),iso=q.sum(),iso_delete=best.sum(),
                 iso_high_ap=(q&b[:,1]).sum(),iso_full_delete=(q&b[:,2]).sum(),
                 iso_delete_full=(best&b[:,2]).sum(),higher_Bm=kd[:,0].sum(),
                 iso_delete_full_k=(best&b[:,2]&kd.all(1)).sum()))
            for h,k in enumerate(sm.METHODS):
                mechanism.append(dict(group=label,direction=direction,method=k,points=len(z),
                    mean_wins=wins[z,d,0,h].sum(1).mean(),AP192=wins[z,d,0,h,REF.index('AP192')].sum(),
                    raw=wins[z,d,0,h].all(-1).sum(),all12=wins[z,d,:,h].all((1,2)).sum()))
            for k in DS:
                pair=res[k][0][z,d,0]
                rank.append(dict(group=label,direction=direction,dataset=k,points=len(z),
                  overall=pair.sum(-1).mean(),cross=pair[:,1:3].sum(-1).mean(),
                  **dict(zip(REGIONS,pair.mean(0),strict=True))))
    table('recheck/groups',records,verify)
    table('recheck/controls',mechanism,verify)
    table('recheck/rank',rank,verify)
    print('points',len(table_rows),'readouts',len(all_readouts),'complement',len(focal),'verified',verify)


def main(verify):
    install()
    x,meta,data=receive()
    rows=csv_rows(OUT/'cases.csv')
    groups=read_groups(rows)
    res={k:product_view(k,data,meta,x,rows,verify)for k in DS}
    summarize(rows,groups,x,res,verify)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
