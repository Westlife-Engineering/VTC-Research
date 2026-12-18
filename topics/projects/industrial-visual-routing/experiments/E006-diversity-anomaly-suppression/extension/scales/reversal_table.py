"""Where first equality fails on a wider grid. Only previously signed rows are read."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from analysis6 import checked_csv
from common6 import csv_rows, load, hashfile, require, run_dir

OUT=Path(__file__).resolve().parent/'results'


def scan(table,levels):
    where=run_dir(table)
    signed=load(where/'accepted.json')
    path=where/'scan.csv'
    signature=signed['raw']['scan']['sha256']
    require(signature==hashfile(path),'scan replaced')
    g=defaultdict(list)
    for row in csv_rows(path):
        g[row['id'],row.get('mode','lambda')].append(row)
    require(len({t[0] for t in g})==876,'wrong images')
    for (name,axis),group in g.items():
        grid=[float(r['level']) for r in group]
        require(len(grid)==levels and grid==sorted(set(grid)) and grid[0]==0,'wrong levels')
        for low in ([False,True] if axis=='lambda' else [False]):
            s=group[::-1] if low else group
            reference='V' if low else ('AN' if axis=='lambda' else 'saturated')
            for kind in ['same_order','same_set']:
                key=('v_' if low else '')+kind
                equality=[int(v[key]) for v in s]
                require(set(equality)<={0,1} and 1==equality[-1],'unreached limit')
                first=equality.index(1)
                suffix=next((i+1 for i in reversed(range(len(s))) if not equality[i]),0)
                drops=[i for i in range(1,len(s)) if equality[i]<equality[i-1]]
                require((len(drops)>0)==(first!=suffix),'wrong suffix')
                tag=dict(dataset=s[0]['dataset'],category=s[0]['category'],axis=axis,
                         toward=reference,criterion=kind,scan_sha256=signature)
                anomalies=[]
                for i in drops:
                    after=equality.index(1,i+1)
                    field='v_' if low else ''
                    anomalies.append(dict(**tag,sample=name,before=s[i-1]['level'],
                                          reversal=s[i]['level'],return_point=s[after]['level'],
                                          different_cells=s[i][field+'different_cells'],
                                          first_different_step=s[i][field+'first_different_step']))
                yield tag,anomalies,(float(s[first]['level']),float(s[suffix]['level']))
    require(signature==hashfile(path) and signed==load(where/'accepted.json'),'changed while reading')


def run(verify):
    start=time.process_time()
    events=[]
    groups=defaultdict(list)
    for table,levels in [('normal-weight-path',69),('normal-scale-limit-path',35)]:
        for tag,drops,points in scan(table,levels):
            events+=drops
            for ds,cat in [(tag['dataset'],tag['category']),(tag['dataset'],'ALL'),('ALL','ALL')]:
                groups[tuple(dict(tag,dataset=ds,category=cat).items())].append((*points,len(drops)))
    records=[]
    for keys,items in sorted(groups.items()):
        a,b,n=np.asarray(items).T
        flags=int((n>0).sum())
        require(np.count_nonzero(a!=b)==flags,'event count')
        record=dict(keys)
        record.update(images=len(items),affected=flags,reversals=int(n.sum()))
        for v,key in [(a,'first_equal'),(b,'equal_suffix')]:
            for label,z in zip(('min','p10','median','p90','max'),np.quantile(v,[0,.1,.5,.9,1]),strict=True):
                record[key+'_'+label]=z
        records.append(record)
        if record['dataset']=='ALL':
            print(record['axis'],record['toward'],record['criterion'],len(items),flags,int(n.sum()),
                  np.median(a),np.median(b),flush=True)
    require(len(records)==8*32,'missing products')
    for stem,rows in [('reversals',events),('ends',records)]:
        print(stem,checked_csv(OUT/('grid_'+stem+'.csv'),rows,verify))
    print('CPU',time.process_time()-start,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args().verify)
