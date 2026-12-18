"""P18. Verify prior choices, all aggregate scores and product-level proxy diagnostics."""
import argparse
from statistics import mean
from common6 import DS,require
from analysis6 import keyed
import proxy_assess as report
from proxy_assess import p,study
import additional_tables as emit


def curves(tables,scores):
    pred=keyed(tables['prediction'],'dataset','arm')
    assignments=keyed(tables['assignments'],'arm')
    for ds in DS:
        q=scores[ds]
        all_rows=[r for r in tables['endpoints'] if r['dataset']==ds]
        cats={r['category'] for r in all_rows}
        base={(r['signal'],r['category']):(r['low'],r['high']) for r in all_rows if r['mode']=='G'}
        for s,k,x in p.GROUPS:
            rows=[r for r in all_rows if r['signal']==s and r['mode']==k and float(r['tail'])==x]
            require(len(rows)==len({r['category'] for r in rows})==len(cats),'edge count')
            arms=[p.SEEN[s,k,x,t] for t in p.T if 1.<=t<=3.]
            same=sum(base[s,r['category']]==(r['low'],r['high']) for r in rows)
            item=dict(dataset=ds,signal=s,mode=k,tail=x,products=len(rows),repeated_pair=same,
                 same=sum(int(v['same']) for v in rows),
                 stability=mean(int(r['same_after_omit'])/int(r['n']) for r in rows),
                 new=sum(int(assignments[v]['new']) for v in arms),
                 shift=mean(float(r['shift']) for r in rows))
            require(len(arms)==8,'central grid')
            for m in ('micro_tp','fp','tp','auroc','ap','AP192_strict','P3_strict'):
                key=p.P3+'_strict' if m=='P3_strict' else m
                for prefix,name in (('',''),('REM_','removed_'),('ONLY_','only_')):
                    item[name+m]=mean(float(q[prefix+a][key]) for a in arms)
            item['prediction']=mean(float(pred[ds,a]['predicted']) for a in arms)
            item['excess']=mean(float(pred[ds,a]['excess']) for a in arms)
            require(abs(item['prediction']+item['excess']-item['auroc'])<1.e-11,'inconsistent diagnostics')
            tables['curves'].append(item)
    require(len(tables['curves'])==456 and len(tables['groups'])==3*28*152 and
            len(pred)==3*2584,'readout integrity')


def publish(verify):
    study.install()
    stamp=study.check()
    ids=emit.identity(study,stamp,'P18',(*emit.PAST,'transmission','equal_support'))
    selected=[p.SEEN[s,k,x,2.] for s,k,x in p.GROUPS if x==.25 or x==0.]
    tabs,scores=emit.standard(report,stamp,ids,selected,('endpoints','prediction','groups'))
    curves(tabs,scores)
    require(study.check()==stamp,'source drift')
    emit.save(tabs,p.OUT,verify)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--verify',action='store_true')
    publish(a.parse_args().verify)
