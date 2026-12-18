"""Independent validation of official working points and product-balanced ranks.

No use of bootstrap internals or of the code under test to compute the metrics.
"""
from pathlib import Path
import math
import os
import sys
import time

import numpy as np

from analysis6 import keyed
from common6 import DS, R, csv_rows, hashfile, load, require
from verification.archived import install


def audit(ds,arms,cal,s0,test,s,read):
    import sklearn
    from sklearn.metrics import average_precision_score, roc_auc_score
    started=time.time()
    cpu=time.process_time()
    ar=tuple(arms)
    require(s0.shape==(len(cal),len(ar)) and s.shape==(len(test),len(ar))
            and np.isfinite(s0).all() and np.isfinite(s).all(),'matrix')
    require(not any(r['gold'] for r in cal) and not
            set(x['group_id'] for x in cal)&set(x['group_id'] for x in test),'calibration')
    cal_product=np.array([r['category'] for r in cal])
    product=np.array([r['category'] for r in test])
    products=sorted(set(product))
    require(set(products)==set(cal_product),'products')
    normal=np.array([not r['gold'] for r in test])
    micro=np.array([bool(r.get('micro')) for r in test])
    require(not np.any(micro&normal),'invalid micro')
    cut=keyed(read('thresholds'),'category','arm')
    report=keyed(read('quality'),'arm')
    local=keyed(read('by_product'),'category','arm')
    require(len(cut)==len(local)==len(products)*len(ar) and set(report)==set(ar),'coverage')
    err={'ap':0.,'auroc':0.}
    n_checked=0
    def match(key,row,fields):
        require(row['dataset']==ds and row['category']==key and row['arm']==arm,'dimension drift')
        for k,v in fields.items():
            if k in err:
                e=abs(float(row[k])-v)
                require(e<1e-12,(ds,key,arm,k,e))
                err[k]=max(err[k],e)
            else:
                require(float(row[k])==v,(ds,key,arm,k,v))
    for j,arm in enumerate(ar):
        records=[]
        for key in products:
            a=cut[key,arm]
            values=sorted(s0[cal_product==key,j].tolist())
            rank=math.ceil(len(values)*95/100)
            threshold=values[rank-1]
            match(key,a,dict(cutoff=threshold,n=len(values),rank=rank,ties=values.count(threshold),
                    false_positives=sum(v>threshold for v in values)))
            ix=product==key
            pred=s[ix,j]>threshold
            y=~normal[ix]
            p=s[ix,j]
            flat=dict(normal=sum(~y),micro=sum(micro[ix]),positive=sum(y),fp=sum(pred&~y),
                      tp=sum(pred&y),micro_tp=sum(pred&micro[ix]),
                      ap=average_precision_score(y,p),auroc=roc_auc_score(y,p))
            match(key,local[key,arm],flat)
            records.append(flat)
            n_checked+=1
        agg={k:math.fsum(r[k] for r in records)/(len(records) if k in err else 1)
             for k in records[0]}
        match('ALL',report[arm],agg)
    result=dict(dataset=ds,scikit_learn=sklearn.__version__,arms=len(ar),product_scores=n_checked,
                products=len(products),cal=len(cal),test=len(test),worst_auroc_error=err['auroc'],
                worst_ap_error=err['ap'])
    print('external audit',result,'CPU',time.process_time()-cpu,'wall',time.time()-started,flush=True)
    return result


def run(mode):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    install()
    if mode=='adaptive':
        sys.path.insert(0,str(Path(__file__).parent/mode))
        import policy
        from policy_run import data
        from public_tables import read_table
        for ds in DS:
            audit(ds,policy.ALL_IDS,*data('cal',ds)[:2],*data('test',ds)[:2],lambda k: read_table(ds,k))
    elif mode=='factor':
        from design import COMBINED
        from stages import load_scores
        from freeze import check
        from factor_statistics import read_table
        stamp=check()
        for ds in sys.argv[2:] or DS:
            audit(ds,COMBINED,*load_scores('cal',ds,stamp),*load_scores('test',ds,stamp),
                  lambda k: read_table(ds,k))
    else:
        raise ValueError(mode)


if __name__=='__main__':
    run(sys.argv[1])
