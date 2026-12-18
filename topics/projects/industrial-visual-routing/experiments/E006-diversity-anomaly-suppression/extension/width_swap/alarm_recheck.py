"""Post hoc check. Equal aggregate counts can hide two-way alarm changes."""
import argparse
import numpy as np
from common6 import DS,hashfile,load,require,run_dir
from analysis6 import checked_csv,keyed
from statistics6 import read_calibration
from verification.archived import install
import swap as s
import swap_assess as study
import route_statistics as rs


def review(d,stamp):
    ref=run_dir('swap-cal-'+d)
    raw=load(ref/'accepted.json')
    require(raw['stamp']==stamp and raw['cuts']==hashfile(ref/'cuts.json'),'P20c calibration')
    cal=read_calibration(ref/'cuts.json')
    q,x,_=s.data('test',d,load(s.LOCK)['spec']['old'])
    flags=rs.alarms(q,x,s.ARMS,cal.cuts)
    qual=keyed(rs.read(s.tag(d),'quality',stamp),'arm')
    cat=np.array([r['category'] for r in q])
    good=np.array([not r['gold'] for r in q])
    micro=np.array([bool(r.get('micro')) for r in q])
    pos=np.array([s.AT[k] for k in s.WIDE])
    out=[]
    for mode in ('B','R','H'):
        cols=np.array([s.AT[s.names(k)[mode]] for k in s.WIDE])
        rows=[dict(dataset=d,arm=a,reference=s.names(a)[mode]) for a in s.WIDE]
        for label,use in (('fp',good),('micro_tp',micro),('tp',~good)):
            total=np.asarray([float(qual[a][label])-float(qual[s.names(a)[mode]][label]) for a in s.WIDE])
            delta=flags[use][:,pos].astype(np.int8)-flags[use][:,cols].astype(np.int8)
            positive=(delta>0).sum(0)
            negative=(delta<0).sum(0)
            bound=sum(abs(delta[cat[use]==c].sum(0)) for c in sorted(set(cat)))
            require(np.array_equal(total,positive-negative) and np.all(bound<=positive+negative),
                    'cross-check alarms')
            for j,row in enumerate(rows):
                row.update({label+'_plus':int(positive[j]),label+'_minus':int(negative[j]),
                            label+'_product_min':int(bound[j])})
        out.extend(rows)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    stamp=study.check()
    data=[r for d in DS for r in review(d,stamp)]
    print(checked_csv(s.OUT/'alarm_recheck.csv',data,args.verify))
    for row in data:
        if row['arm'] in ('SW2022','SW0064') and row['reference'].startswith('B_'):
            print(row,flush=True)
