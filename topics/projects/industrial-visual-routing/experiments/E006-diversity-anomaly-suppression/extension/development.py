"""Development-only score check for every old/new column without pruning the grid."""
import argparse

import numpy as np

from analysis6 import checked_csv
from common6 import HERE, csv_rows, require
from design import ALL, ADDED, COMBINED, OUT
from freeze import check, install
from stages import load_scores


def metrics(labels,values):
    order=np.argsort(-values,kind='stable')
    end=np.flatnonzero(np.r_[np.diff(values[order])!=0,True])
    hit=np.cumsum(labels[order])[end]
    fp=end+1-hit
    auc=(np.diff(np.r_[0,fp])*(hit+np.r_[0,hit[:-1]])).sum()/(2*hit[-1]*fp[-1])
    ap=np.sum(np.diff(np.r_[0,hit])/labels.sum()*hit/(end+1))
    return float(auc),float(ap)


def collection(query,scores,arms):
    labels=np.array([s['gold'] for s in query],dtype=np.int64)
    require((len(labels),int(labels.sum()))==(631,246) and len({s['group_id'] for s in query})==631,
            'development split')
    for a,v in zip(arms,scores.T,strict=True):
        auc,ap=metrics(labels,v)
        yield dict(dataset='KSDD2',arm=a,images=len(v),auroc=auc,ap=ap,
                   mean_normal=float(v[labels==0].mean()),mean_positive=float(v[labels>0].mean()),
                   minimum=float(v.min()),maximum=float(v.max()))


def report(verify=False):
    install()
    query,scores=load_scores('dev','KSDD2',check())
    rows=list(collection(query,scores,COMBINED))
    base={r['arm']:r for r in csv_rows(HERE/'results/development.csv')}
    require(set(base)==set(ALL),'missing development anchor')
    for r in rows[:len(ALL)]:
        require(max(abs(float(base[r['arm']][k])-r[k]) for k in ('auroc','ap'))<=1.e-12,
                'inconsistent development ranks')
    print('dev',checked_csv(OUT/'development.csv',rows,verify))
    for k in ('auroc','ap'):
        print('new',k,[(r['arm'],round(r[k],5)) for r in sorted(rows[len(ALL):],
              key=lambda z:-z[k])[:7]])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    report(ap.parse_args().verify)
