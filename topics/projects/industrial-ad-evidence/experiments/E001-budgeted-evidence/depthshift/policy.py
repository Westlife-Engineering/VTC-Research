"""D41a/b. All operational choices are functions only of the observed low image."""
import numpy as np
from validationcost.law import ranklaw
from smalltower.pairs import gate

STATIC={"small":4,"late":2,"mid":3,"cache11":3}
ARMS=(*STATIC,"mix","full11","full12","aligned","farAligned",
      "far11","display11","union11","both11","far12","display12","union12")
LEVEL={"T":(1,1),"R30":(30,2),"R30c":(30,1),"R16":(16,1)}
RANDOM=("far11","display11","union11","both11","far12","display12","union12")
SPLITS=("both","far_only","display_only","neither")


def target(k):
    if k=="cache11":
        return "late"
    return k if k in STATIC else "pair"


def domains(d):
    a=d["far"];b=d["display"]
    return dict(far=a,display=b,union=a|b,both=a&b,far_only=a&~b,display_only=b&~a,neither=~a&~b)


def outcomes(d,k,rule):
    score=target(k)
    src=np.array([float(d["t_"+score])]) if rule=="T" else d["r_"+score]
    cutoff,w=ranklaw(src,*LEVEL[rule])
    t=cutoff[:,None]
    flag=d[score]>t
    x=d["x"]
    if k in STATIC:
        required=early=paid=flag&False
        idx=np.full(flag.shape,STATIC[k])
    else:
        required=gate(x,t,"r15")
        early=x-1.5>t
        np.testing.assert_array_equal(flag&~required,early)
        take={"mix":False,"full11":True,"full12":True,"aligned":True,"farAligned":d["far"]}
        paid=early&(take[k] if k in take else domains(d)[k[:-2]])
        extra=3 if k.endswith("11") else 2 if k.endswith("12") else 1
        idx=np.where(required,1,np.where(paid,extra,0))
    call=required|paid
    y=d["y"];tiny=d["tiny"];n=len(y)
    m=d["matched"]
    keep=flag[:,:n]
    visibility=flag[:,m]
    hidden=flag[:,n:]
    assert visibility.shape==hidden.shape
    v=d["values"][np.arange(n),idx[:,:n]]*keep[:,:,None,None]
    hits=v[:,:,1]
    half=hits[:,:,1].astype(bool)
    assert np.all(~half|tiny)
    net=(half.astype(float)-d["values"][:,0,1,1]*keep)*early[:,:n]
    fields=dict(fp=keep[:,~y].sum(1),tp=keep[:,y].sum(1),micro=keep[:,tiny].sum(1),
        calls=call[:,:n].sum(1),required=required[:,:n].sum(1),paid=paid[:,:n].sum(1),early=early[:,:n].sum(1),
        normal_calls=call[:,:n][:,~y].sum(1),normal_paid=paid[:,:n][:,~y].sum(1),
        positive_calls=call[:,:n][:,y].sum(1),tiny_paid=paid[:,:n][:,tiny].sum(1),
        extra_position=(keep.sum(1) if k=="cache11" else np.zeros(len(w))),
        hit=hits[:,:,0].sum(1),half=half.sum(1),coverage=hits[:,:,2].sum(1),all_half=hits[:,:,3].sum(1),
        two_hit=hits[:,:,4].sum(1),two_half=hits[:,:,5].sum(1),ends_hit=hits[:,:,6].sum(1),
        ends_half=hits[:,:,7].sum(1),half512=v[:,:,0,1].sum(1),up=(net>0).sum(1),down=(net<0).sum(1),
        visible=visibility.sum(1),hidden=hidden.sum(1),visible_only=(visibility&~hidden).sum(1),
        hidden_only=(hidden&~visibility).sum(1),both=(hidden&visibility).sum(1),
        visible_call=call[:,m].sum(1),hidden_call=call[:,n:].sum(1),
        visible_paid=paid[:,m].sum(1),hidden_paid=paid[:,n:].sum(1))
    fields.update(macro_micro=fields["micro"]/tiny.sum(),macro_half=fields["half"]/tiny.sum(),
                  macro_fpr=fields["fp"]/(~y).sum(),macro_coverage=fields["coverage"]/tiny.sum())
    vals={j:w@s for j,s in fields.items()}
    vals["visible_win"]=(d[score][m]>d[score][n:]).sum()
    vals["visible_tie"]=(d[score][m]==d[score][n:]).sum()
    vals["within5"]=w@(fields["macro_fpr"]<=.05)
    base=(src,w,vals,fields,keep[:,tiny],half[:,tiny],keep[:,~y])
    return dict(record=base,early=early[:,:n],paid=paid[:,:n],call=call[:,:n],flag=keep)
