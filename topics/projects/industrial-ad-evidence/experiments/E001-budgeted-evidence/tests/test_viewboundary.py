"""Pure fixtures for the two-view layout and the balanced pair accounting."""
import numpy as np


def test_axes_and_labels():
    import torch
    from engine import IMAGE_TOKEN
    from viewboundary.intervene import ARMS, plan, modify, check_arm
    ix=torch.arange(49)
    visual=torch.stack([ix*0,2*(ix//7),2*(ix%7)])
    ids=torch.tensor([151652]+[IMAGE_TOKEN]*49+[151653,15666,2168,25,220,151652]+[IMAGE_TOKEN]*49+[151653,1,2])
    pos=torch.cat([torch.zeros(3,1,dtype=torch.long),1+visual,
                   torch.arange(15,21).expand(3,-1),21+visual,torch.arange(35,38).expand(3,-1)],1)[:,None,:]
    loc=plan(ids,pos,220)
    assert loc[2:]==(20,1)
    n=len(ids)
    x=torch.arange(n).view(1,n,1).float()
    b=dict(keep=torch.arange(n),bare=x,mask=torch.ones(1,n),pos=pos,text=n)
    space=torch.tensor([-42.])
    for arm in ARMS:
        u=modify(b,arm,loc,space)
        check_arm(u,b,loc,arm,space)
        assert (u["pos"][:,0,-52]-1).tolist()==[1 if arm in ("t1","t1xy0") else 20]+([0,0] if arm in ("xy0","t1xy0") else [20,20])
    assert torch.equal(b["bare"],x)
    assert modify(b,"blank_marks",loc,space)["bare"][0,50:56,0].tolist()==[-42,51,52,53,54,-42]
    assert modify(b,"blank_label",loc,space)["bare"][0,50:56,0].tolist()==[50,-42,-42,-42,-42,55]


def test_first_only():
    from viewboundary.score import metrics,compare,FIRST,TRUTH
    first=np.tile(FIRST,(2,2,1))
    target=np.tile(TRUTH,(2,1,4))
    m=lambda u:metrics(np.stack([u,u,u],axis=3),"defect")
    same=m(first)
    assert same["summary"]["first"]==16 and same["summary"]["D"]==0
    assert same["summary"]["two"]==same["summary"]["swapped"]==0
    assert same["summary"]["hit"]==8 and same["summary"]["options"]==4
    perfect=m(target)
    c=compare(same,perfect)
    assert c["two_gain"]==8 and c["gain"]==8 and c["D_up"]==2 and c["to_second"]==8


def test_reversal():
    from viewboundary.score import metrics,TRUTH,combined
    target=np.tile(TRUTH,(2,1,4))
    x=np.stack([target,target,target],axis=3)
    pos=metrics(x,"defect")
    neg=metrics(-x,"clean")
    both=combined(pos,neg)
    assert both["invert"]==both["both"]==16 and both["two_both"]==8 and both["mean_D"]==1
    flat=combined(pos,metrics(x,"clean"))
    assert flat["both"]==flat["invert"]==flat["mean_D"]==0


def test_fixed_pair_gains():
    from viewboundary.score import paired_delta
    before=np.array([[1,0,1,0],[1,1,1,0],[0,0,0,1]],bool)
    after=np.array([[0,1,1,0],[1,0,1,0],[1,0,1,1]],bool)
    stat=paired_delta(before,after)
    assert stat==dict(pairs=3,n=12,ref=6,hit=7,gain=3,loss=2,net=1,up=1,down=1,unchanged=1)
