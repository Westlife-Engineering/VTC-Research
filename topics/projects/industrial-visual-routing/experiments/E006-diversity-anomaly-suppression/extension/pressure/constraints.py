"""Supplemental audit of minimal counterexamples. All counts refer to finite labels."""
from itertools import combinations
from collections import Counter
import argparse
from post import rows,write,OUT,REF,require,VM,lib


def check(verify):
    comp=rows(OUT,'comparison')
    elig=[i for i,v in enumerate(comp) if v['family']!='reference']
    masks=Counter(int(comp[i]['mask'],2) for i in elig)
    require(len(elig)==37395,'grid')
    subset=[]
    for n in (2,3):
        for items in combinations(range(len(REF)),n):
            mask=sum(1<<(len(REF)-1-j) for j in items)
            total=sum(v for x,v in masks.items() if x&mask==mask)
            subset.append(dict(size=n,controls='|'.join(REF[j] for j in items),labels=total))
        print(n,sum(x['labels']==0 for x in subset if x['size']==n))
    write(OUT,'subsets',subset,verify)
    v,m=(rows(OUT/d,'quality') for d in VM)
    for i in elig:
        require(v[i]['arm']==m[i]['arm']==comp[i]['arm'],'index')
    hist=Counter((int(v[i]['fp']),int(m[i]['fp']),int(m[i]['micro_tp'])) for i in elig)
    out=[]
    for cap in range(34,56):
        for limit in range(8,23):
            y=Counter()
            for (a,b,c),n in hist.items():
                if a<=cap and b<=limit:
                    y[c]+=n
            out.append(dict(max_VisA_fp=cap,max_MVTec_fp=limit,labels=sum(y.values()),
                            best_MVTec_micro=max(y,default=''),detect80=sum(t for k,t in y.items() if k>=80)))
    write(OUT,'bottleneck',out,verify)
    table=[]
    for d in VM:
        base=OUT/d
        old={v['arm'] for v in lib.csv_rows(base/'alert_index.csv') if v['prior']=='1'}
        data=lib.csv_rows(base/'switches.csv')
        for a in REF:
            for product in sorted({v['category'] for v in data}):
                hits=[v for v in data if v['control']==a and v['arm'] in old and v['category']==product]
                require(len(hits)==len(old)==18,'case count')
                info=dict(dataset=d,category=product,control=a)
                for k in hits[0]:
                    if k.startswith(('micro_','normal_')):
                        b=[int(v[k]) for v in hits]
                        for op in (sum,min,max):
                            info[k+'_'+op.__name__]=op(b)
                table.append(info)
    write(OUT,'product_conflicts',table,verify)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    check(ap.parse_args().verify)
