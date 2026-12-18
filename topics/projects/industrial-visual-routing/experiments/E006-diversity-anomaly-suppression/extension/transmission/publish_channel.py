"""Cross-check all grid rows against the continuous sweep. Expose every connected interval."""
import argparse
from itertools import product
import numpy as np

from common6 import DS, hashfile, load, require, run_dir
from analysis6 import keyed
from verification.archived import install
import assess_channel as report
from assess_channel import p,study
import additional_tables as emit
import continuum as sw
import thresholds as th
import route_statistics as rs

GTOL=4*np.finfo(float).eps
TOL=1.e-12
NEAR=(0.,.001,.005,.01)


def end(x):
    return float(x) if np.isfinite(x) else '-inf' if x<0 else 'inf'


def masks(data,q):
    _,micro,fp,tp,auc,ap,_=data.T
    for ref in ('AP192',p.P3,'AnomalyDINO672'):
        r=q[ref]
        yield ('strict','P3' if ref==p.P3 else ref),(micro>float(r['micro_tp']))&(fp<=float(r['fp']))&(
                auc>=float(r['auroc'])-GTOL)
    for amt in NEAR:
        a=auc>=auc.max()-amt-GTOL
        b=ap>=ap.max()-amt-GTOL
        yield ('auroc',amt),a
        yield ('ap',amt),b
        yield ('both',amt),a&b


def overview(tabs,meta,table,matches):
    x=table[:,0]
    for (objective,limit),mask in matches.items():
        runs=list(th.ranges(x,mask))
        row=dict(**meta,objective=objective,limit=limit,regions=len(runs),passing=int(mask.sum()),
                 all_states=len(x),grid_passing=int(mask[th.at(x,p.T)].sum()))
        if runs:
            s=table[mask]
            for j,k in enumerate(th.NAMES):
                row[k+'_min']=s[:,j+1].min()
                row[k+'_max']=s[:,j+1].max()
        tabs['envelope'].append(row)
        for i,(left,right,a,b) in enumerate(runs):
            s=table[a:b+1]
            tabs['ranges'].append(dict(**meta,objective=objective,limit=limit,index=i+1,
                     left_open=end(left),right_closed=end(right),states=len(s),
                     micro_min=s[:,1].min(),micro_max=s[:,1].max(),fp_min=s[:,2].min(),fp_max=s[:,2].max(),
                     auroc_min=s[:,4].min(),auroc_max=s[:,4].max(),ap_min=s[:,5].min(),ap_max=s[:,5].max()))


def intersect(tabs,u,m,panels):
    grid=np.unique(np.concatenate([q for q,r in panels.values()]))
    shared={}
    for ds,(x,items) in panels.items():
        for key,v in items.items():
            shared[(ds,*key)]=v[th.at(x,grid)]
    for what,subset in (('all',DS),('VisA_MVTec',DS[:2])):
        for key in panels[DS[0]][1]:
            status=np.all([shared[(d,*key)] for d in subset],axis=0)
            r=list(th.ranges(grid,status))
            row=dict(scope=what,signal=u,mode=m,objective=key[0],limit=key[1],regions=len(r),
                     states=int(status.sum()),grid_passing=int(status[th.at(grid,p.T)].sum()))
            if not r:
                tabs['intersections'].append(row)
            for j,(a,b,lo,hi) in enumerate(r):
                tabs['intersections'].append(dict(**row,index=j+1,left_open=end(a),right_closed=end(b)))


def main(verify):
    install()
    stamp=study.check()
    rows=emit.identity(study,stamp,'P13')
    examples=[p.SEEN[u,m,2.] for u,m in product(p.SIGNALS,p.MODES)]
    tabs,score=emit.standard(report,stamp,rows,examples,('prediction','endpoints','surfaces'))
    pred=keyed(tabs['prediction'],'dataset','arm')
    all_panels={}
    for ds in DS:
        root=run_dir(sw.tag('test',ds))
        info=load(root/'accepted.json')
        parent=run_dir(sw.tag('cal',ds))
        cal=load(parent/'accepted.json')
        require(info['parents'][sw.tag('cal',ds)]==hashfile(parent/'accepted.json')
                and cal['stamp']==info['stamp']==stamp and cal['categories']==info['categories'],
                'threshold provenance')
        for folder,data in ((parent,cal),(root,info)):
            require(all(hashfile(folder/k)==v for k,v in data['files'].items()),'step files')
        tabs['paths'].append(dict(dataset=ds,cal=parent.name,test=root.name,
             calibration=hashfile(parent/'accepted.json'),states=hashfile(root/'accepted.json'),
             normal_states=cal['product_states'],product_states=info['product_states'],
             pooled=info['pooled_states']))
        product_rows=keyed(rs.read(report.NAME+ds,'by_product',stamp),'category','arm')
        actual=score[ds]
        for u,m in product(p.SIGNALS,p.MODES):
            fname=f'{u}-{m}.npy'
            ids=[p.SEEN[u,m,t] for t in p.T]
            meta=dict(dataset=ds,signal=u,mode=m)
            for j,cat in enumerate(info['categories']):
                data=sw.parent(root,f'{j:02d}-{fname}',stamp,ds,'test')
                vals=data[th.at(data[:,0],p.T),1:]
                expected=np.array([[float(product_rows[cat,a][k]) for k in
                          (*th.NAMES[:-1],'micro_tp_at_05')] for a in ids])
                delta=np.abs(vals-expected).max()
                require(delta<TOL,'grid vs sweep, product')
                tabs['audit'].append(dict(**meta,category=cat,states=len(data),rows=len(ids),error=delta))
            data=sw.parent(root,'all-'+fname,stamp,ds,'test')
            vals=data[th.at(data[:,0],p.T),1:]
            expected=np.array([[float(actual[a][k]) for k in th.NAMES] for a in ids])
            delta=np.abs(vals-expected).max()
            require(delta<TOL,'grid vs sweep, dataset')
            tabs['audit'].append(dict(**meta,category='ALL',states=len(data),rows=len(ids),error=delta))
            flags=dict(masks(data,actual))
            for ref in ('P3','AP192','AnomalyDINO672'):
                flag=flags['strict',ref][th.at(data[:,0],p.T)]
                field=(p.P3 if ref=='P3' else ref)+'_strict'
                require(np.array_equal(flag,[int(actual[a][field]) for a in ids]),'grid vs screen')
            overview(tabs,meta,data,flags)
            all_panels.setdefault((u,m),{})[ds]=(data[:,0].copy(),flags)
            for a,t in zip(ids,p.T,strict=True):
                tabs['curves'].append(dict(**meta,arm=a,t=t,
                    **{k:actual[a][k] for k in th.NAMES},predicted=pred[ds,a]['predicted'],
                    residual=pred[ds,a]['residual']))
            tabs['families'].append(dict(**meta,
                **{('P3' if ref==p.P3 else ref)+'_strict':sum(int(actual[a][ref+'_strict']) for a in ids)
                     for ref in ('AP192',p.P3,'AnomalyDINO672')},
                **{'peak_'+k:max(float(actual[a][k]) for a in ids)
                   for k in ('micro_tp','ap','auroc','micro_at_05')},
                peak_predicted=max(float(pred[ds,a]['predicted']) for a in ids)))
        print('continuous',ds,info['pooled_states'],flush=True)
    for (u,m),panels in all_panels.items():
        intersect(tabs,u,m,panels)
    require(study.check()==stamp,'protocol drift')
    emit.save(tabs,p.OUT,verify)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    main(args.parse_args().verify)
