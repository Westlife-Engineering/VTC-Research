"""Additional examples identified after inspection. Keep original simultaneous inferences."""
import argparse
from collections import defaultdict
import numpy as np
from common6 import ALL, DS, require
from analysis6 import checked_csv, keyed
from decision_tables import setup
from verification.archived import install

CHOSEN={'P6':('LR0259','LR0124','LR0444','LR0658','LR0113'),
        'P7':('RM1025','RM1021','RM1022','RM1023','RM1024','RM0398','RM0724','RM1211',
              'RM1359','RM0813','RM1345','RM0979','RM1252','RM0859')}


def assess(stage,verify):
    install()
    study,p,arms,config,name=setup(stage)
    import route_statistics as rs
    from statistics6 import read_calibration
    from common6 import run_dir
    stamp=study.check()
    out=defaultdict(list)
    selected=CHOSEN[stage]
    detail=tuple(a for arm in selected for a in (arm,'ONLY_'+arm,'REM_'+arm))
    for ds in DS:
        q,x,m=study.data('test',ds,stamp)
        n=name+ds
        def read(k):
            return rs.read(n,k,stamp)
        cuts=read_calibration(run_dir(study.tag('cal',ds))/'cuts.json')
        chosen=m['choices']
        category=np.array([t['category'] for t in q])
        micro=np.asarray([bool(t.get('micro')) for t in q])
        normal=np.asarray([not t['gold'] for t in q])
        mat=rs.alarms(q,x,arms,cuts.cuts)
        for field in ('intervals','thresholds','by_product'):
            out[field].extend(v for v in read(field) if v['arm'] in detail)
        quality=keyed(read('quality'),'arm')
        for a in selected:
            c=arms.index(a)
            physical=chosen[:,p.PATHS.index(a)]
            b=arms.index('AP192')
            require(np.array_equal(x[np.arange(len(x)),physical],x[:,c]),'score mismatch')
            for cat in sorted(set(category)):
                ids=category==cat
                for route in np.unique(physical[ids]):
                    group=ids&(physical==route)
                    row=dict(dataset=ds,category=cat,arm=a,endpoint=ALL[route])
                    for key,u in (('normal',normal),('micro',micro),('positive',~normal)):
                        use=u&group
                        row[key]=int(use.sum())
                        row[key+'_alarm']=int(mat[use,c].sum())
                        row[key+'_gain']=int((mat[use,c]&~mat[use,b]).sum())
                        row[key+'_loss']=int((~mat[use,c]&mat[use,b]).sum())
                    out['frequency'].append(row)
            require(sum(v['micro_alarm'] for v in out['frequency'] if v['arm']==a and v['dataset']==ds)
                    ==int(float(quality[a]['micro_tp'])),'micro balance')
    require(stamp==study.check(),'version')
    for k,v in out.items():
        print(k,checked_csv(study.OUT/('example_'+k+'.csv'),v,verify),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=tuple(CHOSEN))
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    assess(a.stage,a.verify)
