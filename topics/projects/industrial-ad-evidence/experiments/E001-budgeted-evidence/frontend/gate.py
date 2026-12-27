"""No GT used for a stop decision. Fit-derived provisional cuts for development only."""
import argparse
import numpy as np
from common import save,metrics
from frontend.probe import population
from frontend.score import load,score_maps


def gate(product,q,maps,method):
    quant=lambda m: np.partition(m,-2,axis=1)[:,-2:].astype(float).mean(1)
    n=16
    y=np.asarray([r['label']==1 for r in q[n:]])
    tiny=np.asarray([r['tiny'] for r in q[n:]])
    visual=quant(maps['vision'])
    base_perf,b=metrics(visual[n:],y,tiny,visual[:n])
    cheap=quant(maps[method])
    cheap_perf,p=metrics(cheap[n:],y,tiny,cheap[:n],b)
    out=dict(vision=base_perf,cheap=cheap_perf)
    stops={}
    rng=np.random.default_rng(42)
    for name,point,high in [('low25',.25,False),('low50',.5,False),('high',None,True),
                           ('both',.5,True),('both25',.25,True)]:
        low=float(np.quantile(cheap[:n],point)) if point else None
        state=np.zeros(len(y),np.int8)
        if low is not None:
            state[cheap[n:]<=low]=-1
        if high:
            state[p]=1
        pred=np.where(state==0,b,state==1)
        def tally(z):
            return np.array([(z&y).sum(),(z&~y).sum(),(z&tiny).sum()])
        rnd=np.stack([tally(np.where(t==0,b,t==1)) for t in (rng.permutation(state) for _ in range(256))])
        out[name]=dict(tp=int((pred&y).sum()),fp=int((pred&~y).sum()),micro=int((pred&tiny).sum()),
             stop_normal=int((state==-1).sum()),stop_high=int((state==1).sum()),
             calls=int((state==0).sum()),n=len(y),low=low,random_tp_fp_micro=rnd.mean(0).tolist())
        for label,mask in [('micro',tiny),('pos',y),('neg',~y)]:
            out[name][label+'_up']=int((mask & ~b & pred).sum())
            out[name][label+'_down']=int((mask & b & ~pred).sum())
        stops[name]=state.tolist()
        r=out[name]
        print(product,method,name,'calls',r['calls'],len(y),'micro',r['micro'],'fp',r['fp'],
             'tiny changes',r['micro_up'],r['micro_down'],'rnd',rnd.mean(0).round(2).tolist())
    save(product+'-'+method+'.json',dict(ids=[r['id'] for r in q],vision=visual.tolist(),
         front=cheap.tolist(),actions=stops,base=b.tolist(),front_only=p.tolist()))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tap',default='b24p.near')
    args=ap.parse_args()
    results={}
    for product,maps in load(args.tap).items():
        _,q=population(product)
        table=score_maps(product,q,maps)
        cascade={k:gate(product,q,maps,k) for k in maps if k!='vision'} if 'vision' in maps else {}
        results[product]=dict(maps=table,cascade=cascade)
    save('summary.json',dict(tap=args.tap,products=results))


if __name__=='__main__':
    main()
