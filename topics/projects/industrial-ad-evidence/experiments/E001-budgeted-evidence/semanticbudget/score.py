"""OS01. Evaluate a diagnosis, its signed margin, and directional fidelity independently of spatial allocation."""
import numpy as np

from common import expired,save,sha,parent_file,read_jsonl
from handbook.panel import retrieve,CHAPTERS
from multitask.release import BOX,load
from scorecard import dump_metrics,metric,parents,read,table
from semanticbudget.groups import LEVELS
from semanticbudget.layout import SEED,N,MASKS,TRIALS,ALL,MAIN,BASELINES,OTHERS

WORDS = ("title","entry","linked")


def overlap(b):
    """Exact continuous intersection with the union of all boxes; avoid double counting overlapping boxes."""
    boxes = np.array(b["gt_boxes"])*np.array([6/b["width"],6/b["height"]]*2)
    x0,y0,x1,y1 = boxes.T
    edges_x = np.unique(np.r_[np.arange(7),x0,x1])
    edges_y = np.unique(np.r_[np.arange(7),y0,y1])
    x = (edges_x[1:]+edges_x[:-1])*.5
    y = (edges_y[1:]+edges_y[:-1])*.5
    xx,yy = np.meshgrid(x,y)
    on = np.zeros_like(xx,dtype=bool)
    for l,t,r,bottom in boxes:
        on |= (l<=xx)&(xx<r)&(t<=yy)&(yy<bottom)
    mass = np.diff(edges_y)[:,None]*np.diff(edges_x)[None,:]*on
    slot = np.clip(yy.astype(int),0,5)*6+np.clip(xx.astype(int),0,5)
    a = np.bincount(slot.ravel(),weights=mass.ravel(),minlength=36)
    assert a.sum()>0 and np.all(a<=1+1e-7)
    return a/a.sum()


def observations(uid,rid):
    q,t,_ = retrieve(uid)
    h = read(rid)
    assert h["inputs"][0]==uid and h["methods"]==list(ALL) and h["styles"]==list(WORDS)
    assert h["seed"]==SEED and h["count"]==N and h["candidates"]==sha(MASKS.tobytes())
    data = read_jsonl(parent_file(rid,"routes.jsonl"))
    boxes = load("mmad_bbox.json",BOX)
    result = []
    checked = set()
    for u,a,d in zip(q,t,data,strict=True):
        expired()
        c = a["category"]
        j = list(CHAPTERS).index(c)
        assert a["ticket"]==u["ticket"]==d["ticket"] and u["sha256"]==d["digest"]==a["digest"]
        assert d["split"]==u["split"] and d["category"]==c==u["category"]
        v = np.array(d["layouts"])
        assert v.shape==(len(ALL),36) and np.all(v[:3]==np.arange(2,-1,-1)[:,None])
        assert np.all(np.sort(v[3:],axis=1)==LEVELS)
        assert np.array_equal(v[3],v[-8+j]) and np.array_equal(v[4],v[-8+(j+1)%8])
        assert np.array_equal(v[ALL.index("random")],MASKS[d["random"]])
        assert len(d["checks"])==(0 if c in checked else 4)
        assert all(x["error"]<2e-5 for x in d["checks"])
        checked.add(c)
        z = np.array(d["gap"])
        trial = np.array(d["trials"])
        assert z.shape==(len(ALL),3) and trial.shape==(len(TRIALS),3)
        assert np.max(np.abs(trial[:3]-z[:3]))<1e-6
        assert np.allclose(z[ALL.index("replay")],trial[75+np.abs(trial[75:,2]-trial[0,2]).argmin()],atol=1e-6)
        assert np.allclose(z[ALL.index("amplify")],trial[75+(trial[75:,2]*np.sign(trial[0,2])).argmax()],atol=1e-6)
        result.append(dict(category=c,truth=a["kind"],split=d["split"],maps=v,score=z,
             area=overlap(boxes[a["uid"]]),predicted=d["additive"],error=d["rep_error"],
             trial=trial,visual=d["drift"],native=d["half_native"]))
    assert len(result)==h["n"]==96
    return result


def gap(z,label,idx):
    signed = (1-2*label)*z
    dist = (z[idx[:,0]]-z[idx[:,1]])*.5
    return signed,dist


def evaluate(data):
    readings,placement,approx,paired,knockoff = [],[],[],[],[]
    for split in ("pilot","rest","all"):
        for c in ("all",*CHAPTERS) if split=="all" else ("all",):
            expired()
            sub = [u for u in data if (split=="all" or u["split"]==split) and (c=="all" or u["category"]==c)]
            n = len(sub)
            base = dict(split=split,category=c,n=n)
            y = np.array([u["truth"] for u in sub])
            ix = np.array([(i,j) for i,p in enumerate(sub) for j,q in enumerate(sub)
                       if p["truth"]==0 and q["truth"]==1 and p["category"]==q["category"]])
            Z = np.stack([u["score"] for u in sub])
            M = np.stack([u["maps"] for u in sub])
            S = np.stack([u["area"] for u in sub])
            pred = np.stack([u["predicted"] for u in sub])
            err = np.stack([u["error"] for u in sub])
            full,mean = Z[:,0,:],Z[:,1,:]
            for j,a in enumerate(BASELINES+MAIN):
                z = Z[:,j]
                v = M[:,j]
                meta = dict(**base,arm=a)
                ref = M[:,ALL.index("semantic")]
                mass = ((v==2)*S).sum(1)
                placement.append(dict(**meta,fine=mass.mean(),coarse=((v==0)*S).sum()/n,
                          touched=(mass>0).sum(),all_covered=(mass>1-1e-8).sum(),
                          fine_common=((ref==2)&(v==2)).sum()/n,coarse_common=((ref==0)&(v==0)).sum()/n))
                for k,w in enumerate(WORDS):
                    if c!="all" and k!=2:
                        continue
                    signed,g = gap(z[:,k],y,ix)
                    native,orig = gap(full[:,k],y,ix)
                    fixed,uniform = gap(mean[:,k],y,ix)
                    drift = np.abs(z[:,k]-full[:,k])
                    readings.append(dict(**meta,style=w,pairs=len(ix),hit=(signed>0).sum(),correct_pair=(g>0).sum(),
                         zero=(signed==0).sum(),signed=signed.mean(),magnitude=np.abs(signed).mean(),
                         same_full=(signed*native>0).sum(),direction_same=(g*orig>0).sum(),
                         gain=((fixed<=0)&(signed>0)).sum(),loss=((fixed>0)&(signed<=0)).sum(),
                         pair_gain=((uniform<=0)&(g>0)).sum(),pair_loss=((uniform>0)&(g<=0)).sum(),
                         mae=drift.mean(),closer=(drift<np.abs(mean[:,k]-full[:,k])).sum(),
                         embedding_l2=err[:,j].mean()))
                if a in BASELINES:
                    continue
                actual = z[:,2]-mean[:,2]
                projected = pred[:,j]-mean[:,2]
                approx.append(dict(**meta,actual_abs=np.abs(actual).mean(),estimated_abs=np.abs(projected).mean(),
                       mae=np.abs(actual-projected).mean(),right_sign=(actual*projected>0).sum(),
                       corr=np.corrcoef(actual,projected)[0,1]))
                if c=="all":
                    xg = gap(z[:,2],y,ix)[1]
                    for b in ("semantic","visual","random","replay"):
                        if a==b:
                            continue
                        x = Z[:,ALL.index(b),2]
                        yg = gap(x,y,ix)[1]
                        diff = np.abs(z[:,2]-full[:,2])-np.abs(x-full[:,2])
                        paired.append(dict(**meta,other=b,d_error=diff.mean(),closer=(diff<0).sum(),farther=(diff>0).sum(),
                          gain=((yg<=0)&(xg>0)).sum(),loss=((yg>0)&(xg<=0)).sum()))
            # Seven genuine alternate manuals, each changes the layout only. Evaluate against the original text.
            for off in range(8):
                indexes = np.array([ALL.index(OTHERS[(list(CHAPTERS).index(u["category"])+off)%8]) for u in sub])
                z = Z[np.arange(n),indexes,2]
                v = M[np.arange(n),indexes]
                signed,g = gap(z,y,ix)
                knockoff.append(dict(**base,rotation=off,fine=((v==2)*S).sum()/n,
                  hit=(signed>0).sum(),pairs=len(ix),rank=(g>0).sum(),mean_margin=signed.mean(),
                  mae=np.abs(z-full[:,2]).mean(),common=((v==2)&(M[:,3]==2)).sum()/n))
    return readings,placement,approx,paired,knockoff


def main():
    ids = parents()
    data = observations(*ids[:2])
    t = evaluate(data)
    for name,z in zip(("scores","region","linear","pairs","foreign"),t,strict=True):
        table(name+".csv",z)
    z = np.stack([x["score"][0] for x in data])
    half = np.stack([x["native"] for x in data])
    dump_metrics([metric("CLIP semantic readout","mmad",u["arm"],"correct opposing pairs",
            u["correct_pair"],"count","scores.csv") for u in t[0]
            if u["category"]=="all" and u["split"]=="all" and u["style"]=="linked"])
    save("summary.json",dict(inputs=ids,n=len(data),half_flips=(half*z<=0).sum(0).tolist(),maxdiff=float(abs(half-z).max())))


if __name__=="__main__":
    main()
