"""C15d. Independently compare actions, coordinates and scores before mask join."""
import numpy as np
from common import expired,read_jsonl,parent_file,save
from semanticpair.cert_audit import audit
from semanticpair.score_box import touch,P
from semanticpair.cert import SIDE
from semanticpair.cert_plan import original
from semanticpair.dino_box import anchor,shapes
from evidence.verify import groups,mask_pixels
from scorecard import read,parents,table


def ties(d,request):
    height,width=len(d),len(d[0])
    z=np.maximum(d.astype(float)-request["tau"],0.)**2
    best=request["total"]
    exact=near=0
    chosen=None
    for h,w in shapes(SIDE):
        y,u=anchor(height,h)
        x,v=anchor(width,w)
        a=u@z@v.T
        assert a.max()<=best
        exact+=int((a==best).sum())
        near+=int((a>=best*(1.-1.e-12)).sum())
        if chosen is None and a.max()==best:
            i,j=divmod(int(a.argmax()),len(x))
            chosen=[y[i],x[j],y[i]+h,x[j]+w]
    assert chosen==request["rect"] and exact>=1
    return exact,near


def main():
    job,control=parents()[:2]
    cfg=read(job)
    assert read(control)["source"]==cfg["source"]
    summary=audit(job)
    frozen=read(cfg["source"])
    old={r["id"]:r for r in read_jsonl(parent_file(frozen["source"],"predictions.jsonl"))}
    arms=cfg["arms"]
    pairs={(r["id"],r["arm"]):r for r in read_jsonl(parent_file(job,"timing.jsonl")) if r["phase"]=="forward"}
    assert len(pairs)==len(arms)*506
    curve=read(frozen["curve"])
    tie_data=[]
    items=[]
    for p in P:
        expired()
        for s in (336,784):
            rows,_,d,_,_=original(curve,p,s)
            for i,r in enumerate(rows[16:],16):
                for mode in ("median","p25"):
                    uid=r["id"]
                    ref=pairs[uid,f"D{s}.dense.{mode}"]
                    exact,near=ties(d[i],ref)
                    diff=ref["rect"]!=pairs[uid,f"D{s}.dense.median"]["rect"]
                    tie_data.append(dict(product=p,id=uid,side=s,mode=mode,exact=exact,near=near,diff=diff))
        for r in groups(p)[0][16:]:
            uid=r["id"]
            rects=[];flags=[]
            for arm in arms:
                s,method,mode=arm.split(".")
                e=pairs[uid,arm]
                a=old[uid]["maps"][s]
                assert e["product"]==p and all(e[k]==a[k] for k in ("positions","score","alert"))
                always=method in ("dense","exact","peaks")
                allowed=e["alert"] or always
                assert ("rect" in e)==allowed
                if allowed:
                    if mode=="safe":
                        assert e["rect"]==old[uid]["arms"][str(SIDE)][s]["rect"]["safe"]
                    else:
                        d=pairs[uid,s+".dense."+mode]
                        assert all(d[k]==e[k] for k in ("tau","total","rect"))
                        if mode=="median":
                            assert d["rect"]==old[uid]["arms"][str(SIDE)][s]["rect"]["AD"]
                rects.append(e.get("rect",[0,0,0,0]))
                flags.append(e["alert"])
            items.append((r,rects,flags))
    assert len(items)==506
    summary_ties=[]
    for side in (336,784):
        for mode in ("median","p25"):
            a=[r for r in tie_data if r["side"]==side and r["mode"]==mode]
            assert len(a)==506
            summary_ties.append(dict(side=side,mode=mode,n=len(a),changed=sum(r["diff"] for r in a),
                exact=sum(r["exact"]>1 for r in a),near=sum(r["near"]>1 for r in a),
                max_exact=max(r["exact"] for r in a),max_near=max(r["near"] for r in a)))
    table("ties.csv",tie_data)
    table("rgb-ties.csv",summary_ties)
    pos=[];rows=[];alerts=[]
    for r,v,a in items:
        if r["label"]:
            xy=mask_pixels(r["mask_path"],r["mask_sha256"])
            pos.append(r)
            rows.append(touch(xy,np.array(v))/len(xy[0]))
            alerts.append(a)
    c=np.stack(rows)
    al=np.array(alerts,bool)
    assert c.shape==al.shape==(275,len(arms))
    prior=np.load(parent_file(control,"items.npz"),allow_pickle=False)
    old_ix={uid:i for i,uid in enumerate(prior["ids"])}
    ix=np.array([old_ix[r["id"]] for r in pos])
    for m in ("median","p25"):
        assert np.array_equal(c[:,arms.index("D784.dense."+m)],prior["cover"][ix,list(prior["modes"]).index(m)])
    panel=[]
    for pool in ("all","tiny","other"):
        ids=np.array([pool=="all" or (bool(r["tiny"])==(pool=="tiny")) for r in pos])
        for j,k in enumerate(arms):
            vals=c[ids,j]
            alerts=al[ids,j]
            ctrl=".".join([k.split(".")[0],"dense","median"])
            z=c[ids,arms.index(ctrl)]
            if k.split(".")[1] not in ("dense","exact","peaks"):
                z=z*alerts
            h=(vals>.5).astype(int)-(z>.5)
            panel.append(dict(pool=pool,n=len(vals),arm=k,cover=vals.mean(),half=(vals>.5).sum(),hit=(vals>0).sum(),
                    alerts=alerts.sum(),alert_cover=(vals*alerts).mean(),alert_half=(alerts&(vals>.5)).sum(),
                    gain=(h>0).sum(),loss=(h<0).sum()))
    table("rgb-quality.csv",panel)
    flags=[]
    for k in arms:
        z=[pairs[r["id"],k] for r,_,_ in items]
        for lab in ("normal","anomaly"):
            select=[e for e,(r,_,_) in zip(z,items,strict=True) if bool(r["label"])==(lab=="anomaly")]
            flags.append(dict(arm=k,label=lab,n=len(select),alert=sum(e["alert"] for e in select),
                         windows=sum("rect" in e for e in select),work=np.mean([e["work"] for e in select]),
                         forward_ms=np.mean([e["ms"] for e in select])))
    table("rgb-flags.csv",flags)
    save("summary.json",dict(**summary,checks=len(pairs),positive=len(pos),control=control))

if __name__=="__main__":
    main()
