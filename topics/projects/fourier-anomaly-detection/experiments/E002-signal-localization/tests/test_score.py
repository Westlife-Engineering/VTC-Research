import numpy as np
from signalops.score import components, visible_metrics, registration_fields, controls
from signalops.validate import threshold
from signalops.windows import AREAS


def test_integral_coverage_and_components():
    mask=np.zeros((23,65),bool)
    mask[0,0]=mask[1,1]=True
    mask[9:15,12:16]=True
    mask[14:17,28:40]=True
    gs=components(mask)
    assert len(gs)==3 and gs[0][0]['edge'] and gs[0][0]['pixels']==2
    regions=[]
    for i in range(3):
        g=mask.copy()
        a=gs[i][0]
        g[:a['top']]=False
        g[a['bottom']:]=False
        g[:,:a['left']]=False
        g[:,a['right']:]=False
        regions.append(g)
    selectors=list(controls('f',65,23,gs,AREAS))
    assert len(selectors)==3*22
    locs=[r[2] for r in selectors]
    metrics,total,first=visible_metrics(gs,locs)
    for k,(x,y,u,v,s) in enumerate(locs):
        z=np.zeros_like(mask)
        z[y:y+s,x:x+s]=True
        n1=np.array([(g & z).sum() for g in regions])
        z[v:v+s,u:u+s]=True
        n=np.array([(g & z).sum() for g in regions])
        assert np.array_equal(n,total[k])
        assert np.array_equal(n1,first[k])
        assert metrics['coverage'][k]==(2*n>=np.array([g.sum() for g in regions])).mean()
        assert metrics['miss'][k]==int(n.sum()==0)
        assert metrics['weighted'][k]==n.sum()/mask.sum()
    assert registration_fields({'overlap_xyxy':[1,0,65,23]},65,23,65,23,gs)['exposed_regions']==1


def test_half_coverage_keeps_inclusive_threshold_and_control_areas():
    mask=np.zeros((15,31),bool)
    mask[:2,:2]=True
    mask[9:12,11:14]=True
    regs=components(mask)
    out,_,_=visible_metrics(regs,[(1,0,27,0,2)])
    assert out['coverage'][0]==.5 and out['miss'][0]==0 and out['region_miss'][0]==.5
    out,_,_=visible_metrics([],[(1,0,27,0,2)])
    assert all(np.isnan(x).all() for x in out.values())


def test_threshold():
    assert threshold(range(18)) is None
    assert threshold(range(19))==18
    assert threshold(range(32))==31
    assert threshold(range(39))==37
    assert threshold([0]*40)==0
