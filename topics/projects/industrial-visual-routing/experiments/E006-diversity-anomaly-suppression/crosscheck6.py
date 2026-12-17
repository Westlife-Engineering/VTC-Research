"""Optional read-only check against an external metrics implementation, after the analysis gate."""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
from sklearn import __version__
from sklearn.metrics import average_precision_score, roc_auc_score

from analysis6 import accepted_table, keyed
from common6 import ALL, DS, require
from contract6 import check
from stage6 import load_scores


def audit(ds,stamp):
    tables=lambda name:accepted_table('analysis-'+ds,name)
    cuts=keyed(tables('thresholds'),'category','arm')
    by=keyed(tables('by_product'),'category','arm')
    report=keyed(tables('quality'),'arm')
    cal,s0=load_scores('cal-'+ds,stamp)
    test,s=load_scores('test-'+ds,stamp)
    products=sorted({x['category'] for x in test})
    require(len(cuts)==len(by)==64*len(products) and len(report)==64,'product table shape')
    require(not any(x['gold'] for x in cal) and
            {x['group_id'] for x in cal}.isdisjoint(x['group_id'] for x in test),'invalid calibration set')
    labels=np.array([x['gold'] for x in test],dtype=bool)
    small=np.array([bool(x.get('micro',False)) for x in test],dtype=bool)
    require(np.all(~small|labels),'micro must be a positive')
    by_test=np.array([x['category'] for x in test])
    by_cal=np.array([x['category'] for x in cal])
    peak={'auroc':0.,'ap':0.}

    def match(row,labels,sub,pred,auc,ap):
        for key,value in [('auroc',auc),('ap',ap)]:
            err=abs(float(row[key])-value)
            require(err<1.e-12,(ds,row['arm'],row['category'],key,err))
            peak[key]=max(peak[key],err)
        for key,mask in [('fp',~labels),('tp',labels),('micro_tp',sub)]:
            require(int(row[key])==int(np.count_nonzero(pred&mask)),(ds,row['category'],row['arm'],key))

    for j,arm in enumerate(ALL):
        alarm=np.zeros(len(s),dtype=bool)
        aucs=[]
        aps=[]
        for product in products:
            row=cuts[product,arm]
            values=sorted(s0[by_cal==product,j].tolist())
            cutoff=values[(95*len(values)+99)//100-1]
            require(cutoff==float(row['cutoff']) and len(values)==int(row['n'])
                    and values.count(cutoff)==int(row['ties'])
                    and sum(v>cutoff for v in values)==int(row['false_positives']),'cutoff mismatch')
            test_ids=by_test==product
            y=labels[test_ids]
            scores=s[test_ids,j]
            alarm[test_ids]=scores>cutoff
            aucs.append(roc_auc_score(y,scores))
            aps.append(average_precision_score(y,scores))
            match(by[product,arm],y,small[test_ids],alarm[test_ids],aucs[-1],aps[-1])
        match(report[arm],labels,small,alarm,math.fsum(aucs)/len(products),math.fsum(aps)/len(products))
    print(ds,'scikit-learn',__version__,'products x arms',len(cuts),'dataset x arms',len(report),
          'exact cutoffs and counts, max error',peak,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=DS)
    choice=parser.parse_args().dataset
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    stamp=check()
    for dataset in ([choice] if choice else DS):
        audit(dataset,stamp)
