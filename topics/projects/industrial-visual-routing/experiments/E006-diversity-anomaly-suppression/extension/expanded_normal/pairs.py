"""After review, quantify the role of the reference when predicting the 95th percentile."""
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from common6 import DS,csv_rows,require
from analysis6 import checked_csv

OUT=Path(__file__).resolve().parent/'results'


def main(verify):
    cases=[r for r in csv_rows(OUT/'d1/replay.csv') if r['p8_case']=='control'
          and int(r['top10_query_set_differences'])]
    require({r['key'] for r in cases}=={'MVTec/zipper/5','MVTec/zipper/12'} and
            all(int(r['top10_replaced_rows'])==1 for r in cases),'wrong discordant controls')
    cohort={r['key']:r for r in csv_rows(OUT/'d1/cohort.csv')}
    require([cohort[f'MVTec/zipper/{k}']['p16_vs_p8_first_different_step'] for k in (5,12)]==['','113']
         and all(int(cohort[r['key']]['p16_vs_p8_same_set']) for r in cases),'control trajectories')
    rows=[]
    for d in DS:
        table=defaultdict(dict)
        for r in csv_rows(OUT/'transfer'/('product_distributions_'+d+'.csv')):
            table[r['category'],r['group']][r['arm']]=r
        for cat in sorted({cat for cat,group in table}):
            source=table[cat,'loo']
            arms=[k for k,u in source.items() if k!='AP192' and int(u['count'])]
            for group in ('cal_normal','test_normal'):
                goal=table[cat,group]
                for mode in ('pairs','AP192'):
                    pred=arms+(['AP192'] if mode=='AP192' else [])
                    if mode=='pairs':
                        i,j=np.triu_indices(len(pred),1)
                    else:
                        i,j=np.arange(len(pred)-1),len(pred)-1
                    def delta(t,k):
                        x=np.array([float(t[a][k]) for a in pred])
                        return x[i]-x[j]
                    target=delta(goal,'q95')
                    x,y=(np.abs(delta(source,k)-target) for k in ('mean','q95'))
                    rows.append(dict(dataset=d,category=cat,target=group,reference=mode,comparisons=len(x),
                       mean_MAE=x.mean(),q95_MAE=y.mean(),mean_better=int(x.mean()<y.mean()),
                       gap=y.mean()-x.mean(),win=int((x<y).sum()),loss=int((x>y).sum()),tie=int((x==y).sum())))
    print(checked_csv(OUT/'transfer/paired_tail.csv',rows,verify))
    for d in DS:
        for k in ('pairs','AP192'):
            sel=[r for r in rows if r['dataset']==d and r['reference']==k and r['target']=='test_normal']
            print(d,k,*(np.mean([r[name] for r in sel]) for name in ('mean_MAE','q95_MAE')),
                  [r['category'] for r in sel if not r['mean_better']])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    main(ap.parse_args().verify)
