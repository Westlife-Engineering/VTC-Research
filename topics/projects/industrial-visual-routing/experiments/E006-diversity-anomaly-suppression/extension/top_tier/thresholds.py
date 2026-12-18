"""P20b diagnostic. Hold one of the two calibrated cutoffs fixed at a time."""
import argparse
import numpy as np
from common6 import DS,require,run_dir
from statistics6 import read_calibration
from analysis6 import checked_csv,keyed
import tier_assess as a
from tier_assess import p,study
from route_statistics import read


def counts(y,micro,old,new,first,second):
    v={}
    for name,mask in (('fp',~y),('micro',micro),('tp',y)):
        u,x=old[mask],new[mask]
        before,after=u>first,x>second
        swap,cut=x>first,u>second
        n0,n1=before.sum(0),after.sum(0)
        n2,n3=swap.sum(0),cut.sum(0)
        values=dict(before=n0,after=n1,delta=n1-n0,by_score=n2-n0,by_cut=n3-n0,
              interaction=n1-n2-n3+n0,increase=(after&~before).sum(0),decrease=(before&~after).sum(0),
              increase_same=(after&~before&(x==u)).sum(0),decrease_same=(before&~after&(x==u)).sum(0))
        require(np.array_equal(values['increase']-values['decrease'],values['delta']),'wrong transfers')
        v.update({name+'_'+k:z for k,z in values.items()})
    return v


def dataset(d,stamp):
    cuts=read_calibration(run_dir(study.tag('cal',d))/'cuts.json')
    q,x,_=study.data('test',d,stamp)
    quality=keyed(read(a.NAME+d,'quality',stamp),'arm')
    product=keyed(read(a.NAME+d,'by_product',stamp),'category','arm')
    items=p.PATHS[1:]
    base=[p.key(s,k,t) for s,k,t,_,_ in p.SEEN]
    idx={a:j for j,a in enumerate(p.ARMS)}
    j=np.array([idx[a] for a in items])
    i=np.array([idx[b] for b in base])
    total={}
    detail=[]
    for cat in sorted(cuts.cuts):
        k=np.flatnonzero([r['category']==cat for r in q])
        y=np.array([bool(q[r]['gold']) for r in k])
        micro=np.array([bool(q[r].get('micro')) for r in k])
        u=np.array([cuts.cuts[cat][b] for b in base])
        v=np.array([cuts.cuts[cat][a] for a in items])
        m=counts(y,micro,x[np.ix_(k,i)],x[np.ix_(k,j)],u,v)
        for key,val in m.items():
            total[key]=total.get(key,0)+val
        for k,(arm,b) in enumerate(zip(items,base,strict=True)):
            require(float(product[cat,arm]['fp'])==m['fp_after'][k] and
                    float(product[cat,b]['fp'])==m['fp_before'][k],'product counts')
            if arm in a.FOCUS or (d=='KSDD2' and p.DESIGN[arm]['threshold']==2.):
                detail.append(dict(dataset=d,category=cat,arm=arm,base=b,old_cut=u[k],new_cut=v[k],
                                   **{field:int(vec[k]) for field,vec in m.items()}))
    output=[]
    for j,(arm,b) in enumerate(zip(items,base,strict=True)):
        row=dict(dataset=d,arm=arm,base=b,**{field:int(vec[j]) for field,vec in total.items()})
        for k,metric in [('micro','micro_tp'),('fp','fp'),('tp','tp')]:
            require(row[k+'_before']==float(quality[b][metric]) and
                    row[k+'_after']==float(quality[arm][metric]),'incorrect counts')
        output.append(row)
    return output,detail


def main(verify):
    study.install()
    stamp=study.check()
    out,details=[],[]
    for d in DS:
        rows,focus=dataset(d,stamp)
        out.extend(rows)
        details.extend(focus)
    require(study.check()==stamp and len(out)==8514,'displacement scope')
    for key,r in [('recalibration',out),('cut_focus',details)]:
        print(key,checked_csv(p.OUT/(key+'.csv'),r,verify))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    main(ap.parse_args().verify)
