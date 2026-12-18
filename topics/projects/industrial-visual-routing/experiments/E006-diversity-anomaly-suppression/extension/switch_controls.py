"""Post hoc P4 and P8 comparison against the same twelve compression controls."""
import argparse
from pathlib import Path
from itertools import product

import numpy as np
from common6 import DS,R,require,csv_rows,hashfile
from analysis6 import checked_csv,keyed
from control_bands import CONTROLS

DIR=Path(__file__).resolve().parent
LOC=dict(P4=DIR/'conditional/results',P8=DIR/'scales/results/evaluation')
SCOPE={'P4':('CT',8864,9087),'P8':('SC',2356,2575)}


def source(root,d,k):
    spec=keyed(csv_rows(root/d/'source_tables.csv'),'table')[k]
    path=R/spec['path'].removeprefix('.tmp/e006/')
    receipt=R/spec['receipt'].removeprefix('.tmp/e006/')
    require(hashfile(receipt)==spec['receipt_sha256'] and hashfile(path)==spec['sha256'],'table drift')
    rows=csv_rows(path)
    require(len(rows)==int(spec['rows']) and all(r['dataset']==d for r in rows),'source records')
    return rows


def evaluate(k,d):
    root=LOC[k]
    prefix,n,m=SCOPE[k]
    q=keyed(source(root,d,'quality'),'arm')
    products=keyed(source(root,d,'by_product'),'category','arm')
    cats=sorted({c for c,_ in products})
    routes=tuple(a for a in q if a.startswith(prefix))
    require((len(routes),len(q))==(n,m) and len(products)==m*len(cats),'arm inventory')
    arms=CONTROLS+routes
    ref=len(CONTROLS)
    def get(key):
        return np.array([float(q[a][key]) for a in arms])
    def parts(key):
        return np.array([[float(products[c,a][key]) for a in arms] for c in cats])
    micro,fp,auc,ap=[get(v) for v in ('micro_tp','fp','auroc','ap')]
    mi,fa,area=[parts(v) for v in ('micro_tp','fp','auroc')]
    require(np.array_equal(mi.sum(0),micro) and np.array_equal(fa.sum(0),fp)
            and np.max(abs(area.mean(0)-auc))<1.e-12,'product reconciliation')
    def strict(a,b,z):
        return (a[ref:]>a[:ref].max())&(b[ref:]<=b[:ref].min())&(z[ref:]>=z[:ref].max()-1.e-14)
    omit=np.zeros(n,np.int64)
    if len(cats)>1:
        for j in range(len(cats)):
            omit+=strict(micro-mi[j],fp-fa[j],np.delete(area,j,axis=0).mean(0))
    eps=[]
    a=[get('micro_lower'),micro,get('micro_upper')]
    b=[get('fp_lower'),fp,get('fp_upper')]
    for x,y in product(range(3),repeat=2):
        eps.append(strict(np.r_[a[y][:ref],a[x][ref:]],np.r_[b[y][:ref],b[x][ref:]],auc))
    flags=np.asarray(eps)
    wins=[(ap[ref:]>ap[i]) if d=='KSDD2' else
          (micro[ref:]>micro[i])&(fp[ref:]<=fp[i])&(auc[ref:]>=auc[i]-1.e-14)
          for i in range(ref)]
    screen=np.stack(wins).all(0)
    require(np.array_equal(screen,flags[4] if d!='KSDD2' else ap[ref:]>ap[:ref].max()),'screen')
    rows=[]
    for j,name in enumerate(routes):
        i=ref+j
        rows.append(dict(dataset=d,arm=name,micro_tp=int(micro[i]),fp=int(fp[i]),tp=int(float(q[name]['tp'])),
            auroc=auc[i],ap=ap[i],micro_margin=int(micro[i]-micro[:ref].max()),
            fp_margin=int(fp[:ref].min()-fp[i]),auroc_margin=auc[i]-auc[:ref].max(),ap_margin=ap[i]-ap[:ref].max(),
            passed=int(screen[j]),n_passed=sum(int(v[j]) for v in wins),
            eps_n=int(flags[:,j].sum()),omit_n=len(cats) if len(cats)>1 else 0,omit_pass=int(omit[j]),
            **{control:int(v[j]) for control,v in zip(CONTROLS,wins,strict=True)}))
    return rows


def main(k,verify):
    base=LOC[k]
    rows=[v for d in DS for v in evaluate(k,d)]
    x=keyed(rows,'dataset','arm')
    cross=[]
    for v in rows:
        if v['dataset']!=DS[0]:
            continue
        a=v['arm']
        r=[x[d,a] for d in DS]
        passes=all(w['passed'] for w in r)
        cross.append(dict(arm=a,**{d:w['n_passed'] for d,w in zip(DS,r,strict=True)},
                 common=int(passes),first_two=int(all(w['passed'] for w in r[:2])),
                 same_method=int(all(w['AP192'] for w in r)),
                 stable=int(passes and all(w['eps_n']==9 for w in r[:2])),
                 omitted=int(passes and all(w['omit_n']==w['omit_pass'] for w in r[:2]))))
    for name,tab in [('controls',rows),('control_overlap',cross)]:
        print(name,checked_csv(base/(name+'.csv'),tab,verify),flush=True)
    print(k,[sum(v[f] for v in cross) for f in ('common','first_two','same_method','stable','omitted')])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('study',choices=tuple(LOC))
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    main(args.study,args.verify)
