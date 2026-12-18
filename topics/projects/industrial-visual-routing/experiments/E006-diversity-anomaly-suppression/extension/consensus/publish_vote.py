"""P18d. Publish complete response curves and development rule comparisons."""
import argparse
from statistics import mean
from itertools import product
from common6 import DS, require
from analysis6 import keyed

import vote_assess as report
from vote_assess import p,study
import additional_tables as emit


def curves(tabs,scores):
    prediction=keyed(tabs['prediction'],'dataset','arm')
    identities=keyed(tabs['assignments'],'arm')
    for d in DS:
        q=scores[d]
        rows=keyed(study.load(study.LOCK)['spec']['study']['paths']['paths'],'arm')
        require(len(q)==4027 and tuple(rows)==p.PATHS,'P18d records')
        for signal,mode in p.SCHEMES:
            ids=[p.SEEN[signal,mode,t] for t in p.T]
            require(len(ids)==33,'grid')
            group=dict(dataset=d,rule=rows[ids[0]]['rule'],signal=signal,mode=mode)
            points=[]
            for arm,t in zip(ids,p.T,strict=True):
                detail=prediction[d,arm]
                item=dict(group,arm=arm,threshold=t,new=identities[arm]['new'])
                for prefix,label in (('',''),('ONLY_','offset_'),('REM_','removed_')):
                    for k in ('micro_tp','fp','tp','ap','auroc','micro_tp_at_05','AP192_strict',p.P3+'_strict'):
                        item[label+k.replace(p.P3,'previous')]=float(q[prefix+arm][k])
                for k in ('score_auc','score_ap','bits','ordering_ties','predicted','residual','lost',
                          'populated','distinct_endpoints'):
                    item[k]=float(detail[k])
                require(abs(item['predicted']+item['residual']-item['auroc'])<1.e-12
                        and abs(item['lost']+item['auroc']-item['score_auc'])<1.e-12,
                        'P18d ordering identity')
                tabs['curves'].append(item)
                if 1<=t<=3:
                    points.append(item)
            summary=dict(group,n=len(points),new=sum(int(identities[a]['new']) for a in ids))
            for k in ('micro_tp','fp','tp','ap','auroc','AP192_strict','previous_strict','score_auc',
                      'score_ap','bits','ordering_ties','predicted','residual','lost','offset_auroc','removed_auroc'):
                summary[k]=mean(r[k] for r in points)
            for metric in ('micro_tp','auroc','ap'):
                best=max(ids,key=lambda a:float(q[a][metric]))
                summary['peak_'+metric]=q[best][metric]
                summary['arm_'+metric]=best
            tabs['summary'].append(summary)
    require(len(tabs['curves'])==len(prediction)==3960 and len(tabs['summary'])==120,'P18d curves')
    require(len(tabs['book'])==28*12,'reference tables')


def publish(verify):
    study.install()
    stamp=study.check()
    history=(*emit.PAST,'transmission','equal_support','risk_proxy')
    ids=emit.identity(study,stamp,'P18d',history)
    known=keyed(ids,'arm')
    require(not any(int(known[k]['new']) for k in p.CHECKS),'P13 witness marked new')
    focus=[a for pair in report.DEV for a in pair]
    focus.extend(p.SEEN[s,m,2.] for s,m in p.SCHEMES)
    tabs,scores=emit.standard(report,stamp,ids,focus,('book','prediction'))
    curves(tabs,scores)
    require(study.check()==stamp,'P18d sources')
    emit.save(tabs,p.OUT,verify)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    publish(parser.parse_args().verify)
