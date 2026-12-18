"""Descriptive P18 comparisons selected after checking every row. Keep full family radii."""
from collections import defaultdict
import argparse
from common6 import DS, require, csv_rows
from analysis6 import checked_csv
import proxy_assess as r
from proxy_assess import p, study
import route_statistics as rs

PICKS=('PX1304','PX2221','PX1979','PX0706','PX1795','PX2438','PX2032','PX2423','PX0047','PX2377')


def run(verify):
    study.install()
    stamp=study.check()
    inventory={v['arm']:v for v in csv_rows(p.OUT/'assignments.csv')}
    allrows=defaultdict(list)
    for ds in DS:
        tag=r.NAME+ds
        data={v['arm']:v for v in rs.read(tag,'quality',stamp)}
        for arm in PICKS:
            a=p.DESIGN[arm]
            allrows['highlights'].append(dict(dataset=ds,**a,new=inventory[arm]['new'],
                **{g+key:data[g+arm][key] for g in ('','REM_','ONLY_')
                for key in ('micro_tp','fp','tp','auroc','ap','micro_at_05','AP192_strict',p.P3+'_strict')}))
        for v in rs.read(tag,'intervals',stamp):
            if v['arm'].removeprefix('REM_') in PICKS:
                allrows['highlight_intervals'].append(v)
        for key in ('by_product','thresholds'):
            allrows['highlight_'+key]=allrows['highlight_'+key]+[v for v in rs.read(tag,key,stamp)
               if v['arm'].removeprefix('REM_').removeprefix('ONLY_') in PICKS]
        for k in ('all','unique'):
            arms=[a for a in p.PATHS[1:] if k=='all' or int(inventory[a]['new'])]
            for t in p.T:
                take=[a for a in arms if p.DESIGN[a]['threshold']==t]
                if not take:
                    continue
                out=dict(dataset=ds,subset=k,threshold=t,n=len(take))
                for g in ('','ONLY_','REM_'):
                    for key in ('micro_tp','fp','tp','auroc','ap','micro_at_05'):
                        values=sorted(float(data[g+arm][key]) for arm in take)
                        out[g+key+'_mean']=sum(values)/len(take)
                        out[g+key+'_min']=values[0]
                        out[g+key+'_max']=values[-1]
                    for key in ('AP192_strict',p.P3+'_strict'):
                        out[g+key]=sum(int(data[g+arm][key]) for arm in take)
                allrows['threshold_scan'].append(out)
    require(len(allrows['highlights'])==30 and len(allrows['highlight_by_product'])==840,'coverage')
    for k,v in allrows.items():
        print(k,checked_csv(p.OUT/(k+'.csv'),v,verify))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    run(a.parse_args().verify)
