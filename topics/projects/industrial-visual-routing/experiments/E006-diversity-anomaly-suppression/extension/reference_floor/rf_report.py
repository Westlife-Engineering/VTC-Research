"""Public P27b tables and assertions of the exact marginal reconstruction."""
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from rf_run import (DS,V,M,K,OUT,HERE,ROOT,MODES,REPS,REF,check,read,require,install,checked_csv,
                    run_dir,tag,hashfile,s,METRICS)
import rf_attribution as ra


def selection(d,x,cats,names,ix,charts):
    y=x['estimates']
    p=x['products']
    t=x['cuts']
    h=x['gate']
    n=len(names)
    free,original,ceiling,same=ra.leaders(y)
    (passed,fp_same,all_same),margins=ra.rules(y,d==K)
    require(np.all(passed<=fp_same)and np.all(fp_same<=all_same)
            and passed[0][:,ix].all(),'releasing the envelope')
    require(np.array_equal(np.zeros((n,),bool),passed[0].any(0)&~passed[0].all(0)),'fixed mode')
    for mode,modekey in enumerate(MODES):
        for k,z in enumerate(ra.BITS):
            w=free[mode,k]
            o=original[mode,k]
            w0=free[0,k,0]
            ok=(w&w0).any(-1)
            loss=ceiling[mode,k]-same[mode,k]
            require((loss>=0.).all()and np.array_equal(ok,loss==0.),'floor')
            lead=y[mode,ra.COLS[k],1:,:24]
            best=(np.min if z=='fp'else np.max)
            charts['reference'].append(dict(dataset=d,mode=modekey,stat=z,original=' '.join(
                  str(k)for k in np.array(REF)[w0]),original_ties=w0.sum(),
                  stayed=ok.sum(),changed=(~ok).sum(),new_ties=(w.sum(-1)>1).sum(),
                  original_best=best(lead[:,w0],axis=1).mean(),
                  current_best=best(lead,axis=1).mean(),best_of_means=best(lead.mean(0)),
                  price=loss.mean()))
            for j,ctrl in enumerate(REF):
                charts['leaders'].append(dict(dataset=d,mode=modekey,stat=z,arm=ctrl,
                     observed=int(w0[j]),selected=w[:,j].sum(),alone=(w[:,j]&(w.sum(-1)==1)).sum(),
                     credit=(w[:,j]/w.sum(-1)).sum(),restricted=o[:,j].sum(),
                     mean=lead[:,j].mean()))
        for j,name in enumerate(names):
            m,f,a,k=margins[mode,:,:,j]
            success=passed[mode,:,j]
            q=dict(dataset=d,mode=modekey,arm=name,draws=REPS)
            if d!=K:
                causes=(m<=0).astype(int)+2*(f<0)+4*(a< -ra.EPS)
                alone=causes==2
                require(np.array_equal(success,causes==0),'failure counts')
                q.update(**{f'fail_{b}':(causes==b).sum() for b in range(1,8)},
                       fp_recovered=(alone&fp_same[mode,:,j]).sum(),only_fp=alone.sum())
            q.update(pass24=success.sum(),fp_identity=fp_same[mode,:,j].sum(),
                     original_identity=all_same[mode,:,j].sum())
            q.update({z+'_mean':y[mode,i,1:,j].mean()for i,z in enumerate(METRICS)})
            for a,z in enumerate(ra.BITS):
                v=margins[mode,a,:,j]
                q.update({z+'_margin':v.mean(),z+'_wins':(v>0).sum(),z+'_ties':(v==0).sum()})
            charts['passes'].append(q)
    if d==K:
        return
    common,moving=ra.false_alarms(y,p)
    for j,name in enumerate(names):
        for i,cat in enumerate(cats):
            observed=t[i,0,j]
            cut=t[i,1:,j]
            f0=p[i,0,1,0,j]
            m0=p[i,0,0,0,j]
            df=p[i,1,1,1:,j]-f0
            dm=p[i,1,0,1:,j]-m0
            require(not np.any(((df>0)|(dm>0))&(cut>=observed))
                and not np.any(((df<0)|(dm<0))&(cut<=observed)),'cutoff order')
            row=dict(dataset=d,category=cat,arm=name,original=observed,down=(cut<observed).sum(),
                     up=(cut>observed).sum(),same=(cut==observed).sum(),
                     lower=np.quantile(cut,.025),median=np.median(cut),upper=np.quantile(cut,.975),
                     original_fp=f0,original_micro=m0,fp_change=df.mean(),micro_change=dm.mean(),
                     fp_increase=(df>0).sum(),fp_decrease=(df<0).sum(),
                     micro_gain=(dm>0).sum(),micro_loss=(dm<0).sum())
            if j in ix:
                jx=ix.index(j)
                for z,label in enumerate(('micro','fp')):
                    val=h[i,z,:,:,jx]
                    for g,where in enumerate(('low','high')):
                        b=val[g,1:]-val[g,0]
                        row.update({label+'_'+where+'_observed':val[g,0],label+'_'+where+'_net':b.mean(),
                                    label+'_'+where+'_added':np.maximum(b,0).mean(),
                                    label+'_'+where+'_removed':np.maximum(-b,0).mean()})
            charts['cutoffs'].append(row)
        x=ra.decomposition(p[:,:,1,1:,j],common,moving)
        total=x.sum(0)
        require(np.allclose(total[:,-1],-margins[3,1,:,j],atol=1.e-10,rtol=0),'product split')
        for desc,mask in (('all',np.ones(REPS,bool)),('only_fp',(margins[3,0,:,j]>0)&
                (margins[3,1,:,j]<0)&(margins[3,2,:,j]>=-ra.EPS)),
                ('recovered',fp_same[3,:,j]&~passed[3,:,j])):
            if not np.any(mask):
                continue
            for i,cat in enumerate([*cats,'ALL']):
                values=(total if cat=='ALL'else x[i])[mask].mean(0)
                charts['attribution'].append(dict(dataset=d,category=cat,arm=name,
                        condition=desc,draws=mask.sum(),**dict(zip(ra.CONTRIBUTIONS,values,strict=True))))
    for mode,m in enumerate(MODES):
        for j in ix:
            success=passed[mode,:,j]
            for j2 in (*range(24),names.index('BP'+names[j][2:])):
                delta=y[mode,:,1:,j]-y[mode,:,1:,j2]
                ok=(delta[0]>0)&(delta[1]<=0)&(delta[3]>=-ra.EPS)
                charts['pair'].append(dict(dataset=d,mode=m,arm=names[j],against=names[j2],
                      passed=ok.sum(),all24=success.sum(),passed_fp=(delta[1]<=0).sum(),
                      passed_micro=(delta[0]>0).sum(),passed_auc=(delta[3]>=-ra.EPS).sum(),
                      **dict(zip(METRICS,delta.mean(1),strict=True))))


def summarize(store,cases):
    names=[r['case']for r in cases]
    out=[]
    for d in DS:
        for mode in MODES:
            q=[r for r in store['passes']if r['dataset']==d and r['mode']==mode and r['arm']in names]
            require(len(q)==len(names),'coverage')
            fields=['pass24','fp_identity','original_identity']+([]if d==K else['only_fp','fp_recovered'])
            row=dict(dataset=d,mode=mode,cases=len(q),draws=len(q)*REPS)
            for field in fields:
                counts=np.array([r[field]for r in q])
                row.update({field:counts.sum(),field+'_min':counts.min(),
                            field+'_median':np.median(counts),field+'_max':counts.max()})
            for k in METRICS:
                row[k]=np.mean([r[k+'_mean']for r in q])
            if d!=K and mode=='both':
                require((row['only_fp'],row['fp_recovered'])==((12710,6015)if d==V else(7259,2885)),
                    'P27 anchor')
                full=[r for r in store['attribution']if r['dataset']==d and r['arm']in names
                      and r['category']=='ALL'and r['condition']=='all']
                row.update({z:np.mean([r[z]for r in full])for z in ra.CONTRIBUTIONS})
            out.append(row)
    store['summary']=out


def main(verify):
    stamp,spec=check()
    store=defaultdict(list)
    for d in DS:
        rec,x=read(d,stamp)
        selection(d,x,rec['products'],rec['columns'],[rec['columns'].index(j)for j in rec['cases']],store)
    summarize(store,spec['cases'])
    tables={k:checked_csv(OUT/(k+'.csv'),v,verify)for k,v in store.items()}
    require(max(t['bytes']for t in tables.values())<4900000,'large table')
    print({k:v['rows'] for k,v in tables.items()})
    s.rs.fixed(ROOT/'tables.json',dict(stamp=stamp,source={f:hashfile(HERE/f) for f in
         ('rf_report.py','rf_attribution.py','test_rf_attribution.py')},signed={d:hashfile(
         run_dir(tag(d))/'accepted.json')for d in DS},tables=tables),verify)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    install()
    main(a.verify)
