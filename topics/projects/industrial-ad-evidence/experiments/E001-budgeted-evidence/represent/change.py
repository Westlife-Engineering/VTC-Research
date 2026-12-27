"""DINO63e. Compare an offline support change to reusing the query encoder."""
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from mapfusion.subpixel import SUB
from reexpand.dense import head,centers
from reexpand.robust import quality_at
from represent.asymmetric import choices,NAMES,BASE,ANGLED,ROUTES
from represent.join import contrast,stats,STATS
from represent.score import summarize,RULES,FIELDS
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table


def block(job,cfg,p,engine):
    rows,h,g,original=groups(p)
    meta=read(job,p+".json")
    assert meta==read(cfg["source"],p+".json")
    assert meta["ids"]==[r["id"] for r in rows+h]
    if cfg["fold"]==0:
        assert meta["refs"]==[r["id"] for r in original]
    assert len(set(meta["rest"]+meta["refs"]))==64
    tiny=np.array([r["tiny"] for r in rows[16:]],bool)
    y=np.array([r["label"] for r in rows[16:]],bool)
    model=head(cfg["fit"],p)
    masks=targets(rows[16:])
    cache={};output={};artifacts={}
    with np.load(parent_file(job,p+".npz")) as raw,np.load(parent_file(cfg["source"],p+".npz")) as ctrl:
        for q,keys in choices().items():
            routes={}
            for key in keys:
                expired()
                name=f"{q}.{key}."
                s,ix,near,t=[raw[name+field] for field in NAMES]
                assert len(s)==len(rows)+len(h)+56 and s[:16].std()>1.e-8
                pt=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
                if q==key and q in BASE+("p0",):
                    np.testing.assert_array_equal(pt,ctrl[ROUTES[q].name+".point"])
                quality=quality_at(masks,pt[16:len(rows)],56*SUB,tiny,engine,cache)
                routes[key]=(s,quality,ix)
                artifacts[name+"point"]=pt
            for key,obs in routes.items():
                z=summarize(obs,routes[q],rows,g,y,tiny)
                b="self" if key==q else key
                output[q,b]=z
                artifacts[f"{q}.{b}.events"]=z
    for key in ("self",)+BASE+("a98",):
        output["p98",key]=np.mean([output[q,key] for q in ANGLED],0)
    np.savez_compressed(OUT/(p+".npz"),**artifacts)
    save(p+".json",meta)
    print(p,len(output),len(cache),flush=True)
    return output


def summarize_routes(panels,rows):
    u=bootstrap(rows).astype(float)
    flags=np.array([[r["product"]==p for r in rows] for p in P])
    overall=[];diff=[];products=[]
    for (q,key),v in panels.items():
        for ri,rule in enumerate(RULES):
            current=v[ri]
            default=panels[q,"self"][ri]
            tag=dict(query=q,bank=key,rule=rule)
            a=stats(current)
            overall.append(dict(**tag,**a))
            np.testing.assert_allclose(a["common_half"]+a["left_half"]-a["right_half"],
                        stats(default)["half"]-a["half"],atol=1.e-9,rtol=0)
            if key=="self":
                continue
            result,by=contrast(tag,current[None],default[None],u,flags)
            result.pop("min_phase");result.pop("max_phase")
            result.update(common=-a["common_half"],original_only=a["left_half"],new_only=a["right_half"],
                          gain=a["half_down"],loss=a["half_up"])
            np.testing.assert_allclose(result["gain"]-result["loss"],result["half"],atol=1.e-9,rtol=0)
            if q=="p98":
                d=[stats(panels[sub,key][ri]-panels[sub,"self"][ri])["half"] for sub in ANGLED]
                result.update(min_phase=min(d),max_phase=max(d))
            diff.append(result)
            products.extend(by)
    return overall,diff,products


def main():
    job=parents()[0]
    cfg=read(job)
    assert {k:list(v) for k,v in choices().items()}==cfg["arms"]
    rows=[v for p in P for v in groups(p)[0][16:]]
    engine=Review()
    blocks=[block(job,cfg,p,engine) for p in P]
    panels={key:np.concatenate([block[key] for block in blocks],axis=1) for key in blocks[0]}
    if cfg["fold"]==0:
        jobs=parents()[1:3]
        for q,base in (("m98",jobs[0]),("m392",jobs[1]))+tuple((q,jobs[0]) for q in ANGLED):
            k="mean.0.paired" if q not in ANGLED else f"parity.{q[-1]}.paired"
            old=[]
            for p in P:
                with np.load(parent_file(base,p+".npz")) as f:
                    old.append(f[k])
            cols=[FIELDS.index(v) for v in STATS]
            np.testing.assert_array_equal(np.concatenate(old,axis=1)[:,:,cols],panels[q,"self"][:,:,cols])
    overall,diff,products=summarize_routes(panels,rows)
    table("banks.csv",overall)
    table("changes.csv",diff)
    table("bybank.csv",products)
    save("summary.json",dict(job=job,fold=cfg["fold"],keys=cfg["arms"],rules=RULES,fields=FIELDS,engine=engine.meta,
         note="P98 averages four phases, comparing each to its matched query. All change signs favor listed bank when positive except false alarms."))


if __name__=="__main__":
    main()
