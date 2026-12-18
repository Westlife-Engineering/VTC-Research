"""CPU integration trial on development only. No test reads or formal output."""
import time
import numpy as np

from common6 import require
import effects as e
import grid as g
from prepare import get, check, state, install
from resample import BATCHES, METRICS, RAW, evaluate
from statistics6 import calibrate, _prepare
from development import metrics


def run():
    install()
    ds='KSDD2'
    s=check()
    q,x=get('dev',ds,s)
    start,clock=time.time(),time.process_time()
    gate=state('dev',ds,s)
    # Interleave complete normal development groups to form a pseudo-calibration.
    require(all(r['split']=='dev' for r in q) and len(set(r['group_id'] for r in q))==len(q),
            'only independent development inputs')
    normal=np.flatnonzero([not r['gold'] for r in q])
    ii=normal[::2]
    jj=np.setdiff1d(np.arange(len(q)),ii)
    def block(ids,label):
        rows=[{key:q[i][key] for key in ('id','group_id','source','category','gold','micro','texture')
               if key in q[i]} for i in ids]
        return _prepare(ds,label,rows,x[ids],g.ARMS,None)
    c,t=block(ii,'cal'),block(jj,'test')
    cal=calibrate(ds,c.samples,c.scores,arm_ids=g.ARMS)
    values=[evaluate(c,t,cal.cuts,b,z,9) for b,z in BATCHES]
    complete,products=[np.concatenate(v,axis=2) for v in zip(*values)]
    est=dict(zip(METRICS,complete))
    product=dict(zip(RAW,products.swapaxes(0,1)))
    rows,by=e.observed(ds,t.samples,t.scores,cal,est,product,list(t.products))
    partition=e.partition(ds,t.samples,t.scores,gate[jj],est['auroc'][0])
    require(len(rows)==len(partition)==len(by)==9087,'joint output coverage')
    require(len(e.contexts(ds,est))==3255 and len(e.nonadditive(ds,est)[0])==7272,
            'mechanism output coverage')
    for k,v in e.differences(ds,est):
        require(len(v)==(30 if k=='families' else 8864),'reference output coverage')
    selected=np.random.default_rng(17).choice(len(g.ARMS),132,replace=False)
    labels=t.labels>0
    for j in selected:
        auc,ap=metrics(labels,t.scores[:,j])
        np.testing.assert_allclose([auc,ap],[rows[j]['auroc'],rows[j]['ap']],rtol=0,atol=5.e-14)
        expected=sorted(c.scores[:,j])[int(np.ceil(.95*len(ii)))-1]
        p=t.scores[:,j]>expected
        require((p&(t.labels==1)).sum()==rows[j]['micro_tp'] and (p&~labels).sum()==rows[j]['fp'],
                'threshold readout')
    for b in BATCHES[1:]:
        # A column crossing the edge sees exactly the same bootstrap draws.
        left=b[0]-1
        repeat,raw=evaluate(c,t,cal.cuts,left,left+2,9)
        np.testing.assert_array_equal(complete[:,:,left:left+2],repeat)
        np.testing.assert_array_equal(products[:,:,left:left+2],raw)
    print('verified 32 tiles, 31 boundaries, 9087 columns, 132 oracle comparisons',
          'wall',time.time()-start,'cpu',time.process_time()-clock,flush=True)


if __name__=='__main__':
    run()
