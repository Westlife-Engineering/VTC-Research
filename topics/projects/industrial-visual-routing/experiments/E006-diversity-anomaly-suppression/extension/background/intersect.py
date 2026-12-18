"""Intersect empirical near-peak regions in exact rational endpoints, retaining singleton ties."""
import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path

from analysis6 import checked_csv
from common6 import DS, csv_rows, hashfile, load, require, run_dir

OUT=Path(__file__).resolve().parent/'results'


def intersect(a,b):
    x,y,u,v=a
    l,r,s,t=b
    lo=max(x,l)
    hi=min(y,r)
    left=int((x!=lo or u) and (l!=lo or s))
    right=int((y!=hi or v) and (r!=hi or t))
    return (lo,hi,left,right) if lo<hi or lo==hi and left and right else None


def value(s):
    return float(s) if s in ('+inf','-inf') else Fraction(s)


def regions(rows):
    return [(value(r['left']),value(r['right']),int(r['include_left']),int(r['include_right'])) for r in rows]


def run(verify):
    path=run_dir('amplitude-line')/'accepted.json'
    summary=load(path)
    require(hashfile(OUT/'ranges.csv')==summary['tables']['ranges']['sha256'],'changed ranges')
    source=csv_rows(OUT/'ranges.csv')
    records=[]
    def key(r):
        return r['field'],int(r['k']),float(r['loss'])
    for scope in ('three','six'):
        goals=[(d,'auroc' if d!='KSDD2' else 'ap') for d in DS] if scope=='three' else list(product(DS,('auroc','ap')))
        for field,k,loss in sorted({key(r) for r in source}):
            regions0=[(float('-inf'),float('inf'),0,0)]
            for d,m in goals:
                rows=[r for r in source if key(r)==(field,k,loss) and r['dataset']==d and r['metric']==m]
                require(len(rows)==int(rows[0]['regions']),'line coverage')
                regions0=[part for a,b in product(regions0,regions(rows)) if (part:=intersect(a,b))]
            label=dict(scope=scope,field=field,k=k,loss=loss,count=len(regions0))
            for i,(x,y,a,b) in enumerate(regions0):
                records.append(dict(**label,index=i,low=float(x),high=float(y),left=str(x),right=str(y),
                                    include_left=a,include_right=b,point=int(x==y)))
            if not regions0:
                records.append(label)
    cols=('scope','field','k','loss','count','index','low','high','left','right','include_left','include_right','point')
    result=[{k:r.get(k,'') for k in cols} for r in records]
    print('intersections',checked_csv(OUT/'intersections.csv',result,verify),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    run(args.parse_args().verify)
