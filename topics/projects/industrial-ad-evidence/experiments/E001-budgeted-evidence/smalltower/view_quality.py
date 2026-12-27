"""DINO12b. Offline oracle from all DINO12a readings and their two peak IDs.

Location denotes the two winners in the last layer actually evaluated at
the highest resolution. For m14, re-evaluate the location at every random
cut. It is not the union of all layers or the first-stage selection.
"""
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups,mask_cells
from scale.score import alerts
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.pairs import formula,online,cutoff_law,summarize
from smalltower.views import design,views,prior,reference

BASE="280b12.784b12f.r15.need"


def calc(a,data):
    x=data[a.x]
    if a.y:
        y=data[a.y]
        s=formula(x,y,a.op)
        flag,call=online(x,y,max(s[:16]),a.op)
    else:
        s=x
        flag=s>max(s[:16])
        call=np.zeros(len(s),bool)
    assert np.array_equal(flag,s>max(s[:16]))
    return s,call


def study(a,rows,g,z,hits,obs):
    s,call=calc(a,z)
    if a.mode=="all":
        call[:]=True
    tiny=g["pos"][g["tiny"][g["pos"]]]
    neg=g["neg"]
    vals,mass=cutoff_law(s[neg])
    if a.y:
        flag,opened=online(z[a.x][tiny],z[a.y][tiny],vals[:,None],a.op)
        if a.mode=="all":
            opened[:]=True
    else:
        flag=s[tiny]>vals[:,None]
        opened=np.zeros_like(flag)
    head=hits[a.x];tail=hits[a.y or a.x]
    at_stop=np.where(call[tiny],tail,head)
    at_cut=np.where(opened,tail,head)
    d,pred,beats,m=summarize(s,g,rows)
    np.testing.assert_allclose(mass@flag,m,atol=1.e-14)
    d.update(calls=int(call[16:len(rows)].sum()),normal_calls=int(call[neg].sum()),
            tiny_calls=int(call[tiny].sum()),hit=int(at_stop.sum()),alert_hit=int((at_stop&pred[tiny]).sum()),
            m14_hit=float((mass@(flag&at_cut)).mean()))
    obs.update(flag=pred,hits=at_stop,prob=m,beats=beats)
    return d,s,call


def single_name(a):
    sizes=[v.side for v in (a.x,a.y) if v]
    return "s"+"_".join(map(str,sizes))+".b"+"_".join(map(str,a.x.taps))


def main():
    d9,d11=parents()[:2]
    index={read(r)["side"]:r for r in parents()[2:10]}
    ref=reference(index)
    plan=design()
    by=[];margins=[]
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        ids=[r["id"] for r in rows+h]
        dense=read(d11,p+".json")
        assert ids==dense["ids"]==read(d9,p+".json")["ids"]
        tiny=g["pos"][g["tiny"][g["pos"]]]
        neg=g["neg"]
        masks={side:mask_cells([rows[i] for i in tiny],side//14) for side in index}
        z={};hits={};records={};comp={}
        for v in views(plan):
            data,where=prior(v,ref,ids)
            z[v]=np.mean(np.stack([standard(x) for x in data.T]),axis=0)
            hits[v]=np.take_along_axis(masks[v.side],where[tiny,-1],axis=1).sum(-1)>0
        with np.load(parent_file(d9,p+".npz")) as src:
            for name,a in plan.items():
                if a.mode=="perm":
                    continue
                info={}
                d,s,call=study(a,rows,g,z,hits,info)
                err=0.
                if (a.mode=="fixed" and a.x.method=="g2") or a.op=="mean":
                    ctrl=np.array(dense["scores"][single_name(a)])
                    err=np.max(abs(ctrl-s))
                    assert err<1.e-4 and np.array_equal((ctrl>max(ctrl[:16]))[16:],(s>max(s[:16]))[16:])
                if a.op=="r15" and a.y.side==784 and a.y.taps==(12,):
                    key="g2_"+a.y.method
                    err=np.max(abs(s-src[key+".score"]))
                    assert err<1.e-12
                    if a.mode=="need":
                        assert np.array_equal(call,src[key+".call"])
                comp[name]=info
                records[name]=dict(scores=s.tolist(),call=np.flatnonzero(call).tolist(),cut=float(max(s[:16])),
                                   pos_hits=info["hits"].tolist())
                d.update(product=p,arm=name,max_error=err)
                by.append(d)
        save(p+".json",dict(ids=ids,records=records))
        x=comp[BASE]
        for name,y in comp.items():
            a=x["flag"];b=y["flag"]
            common=alerts(x["beats"]&y["beats"],14)
            margins.append(dict(product=p,arm=name,base=BASE,
                micro_up=int((~a[tiny]&b[tiny]).sum()),micro_down=int((a[tiny]&~b[tiny]).sum()),
                fp_up=int((~a[neg]&b[neg]).sum()),fp_down=int((a[neg]&~b[neg]).sum()),
                hit_up=int((~x["hits"]&y["hits"]).sum()),hit_down=int((x["hits"]&~y["hits"]).sum()),
                m14_delta=(y["prob"]-x["prob"]).mean(),up=(y["prob"]-common).sum(),down=(x["prob"]-common).sum()))
    out=[];metrics=[]
    for k in comp:
        rows=[r for r in by if r["arm"]==k]
        x=[r for r in margins if r["arm"]==k]
        assert len(x)==len(rows)==6
        row=dict(arm=k,base=BASE,max_error=max(r["max_error"] for r in rows))
        for items in (rows,x):
            for q in items[0]:
                if q in ("cut","product","arm","base","max_error"):
                    continue
                v=np.array([r[q] for r in items])
                row[q]=v.mean() if q in ("m14","roc05","roc05_all","auc_all","m14_hit","m14_delta") else v.sum()
                if q=="m14_delta":
                    t=(v.sum()-v)/5
                    row.update(loo_min=t.min(),loo_max=t.max(),positive=int((v>1.e-10).sum()))
        out.append(row)
        metrics.append(metric("DINO12b","six-dev",k,"m14",row["m14"],"fraction","macro.csv"))
    for k,items in (("macro",out),("product",by),("margin",margins)):
        table(k+".csv",items)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,d9=d9,d11=d11,products=P,n=506,base=BASE,
        interpretation="Two actual patch centers at the last read of the final requested view. Delta is arm minus base.",
        m14_hit="Probability of both alarm and true patch overlap, re-evaluating the route at each cutoff.",
        perm="Budget shuffles are evaluated against the service logs separately."))


if __name__=="__main__":
    main()
