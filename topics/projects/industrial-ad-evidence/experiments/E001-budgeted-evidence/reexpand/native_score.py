"""DINO77b. Native controls for single and two-field readings at matched depth."""
from contextlib import ExitStack
import numpy as np
from common import parent_file,save,expired
from contrast.score import P
from reexpand.dense import centers,head
from reexpand.native_maps import name,SIZES,ALL,PAIRS
from reexpand.panel import Panel,merge,BOOT
from reexpand.stage import Route
from reviewpath.cpu import Review
from scorecard import parents,read,table


def compressed(link):
    return "b"+str(link[0]) if len(link)==1 else "map."+".".join(map(str,link))


def plans():
    for s in SIZES:
        for link in PAIRS:
            yield "gain",name(s,link),name(s,(11,))
            other=next(x for x in link if x!=11)
            yield "other",name(s,link),name(s,(other,))
        for link in ALL:
            yield "matched",compressed(link),name(s,link)
            if link!=(11,):
                yield "anchor","b11",name(s,link)
        for link in PAIRS:
            yield "cheaper",compressed(link),name(s,(11,))
    for link in PAIRS:
        yield "gain",compressed(link),"b11"


def collect(panel,native,links,dense,prior,model,tests):
    p=panel.p
    members=None
    for s,j in zip(SIZES,native,strict=True):
        m=read(j,p+".json")
        assert m["ids"]==panel.ids
        if members is None:
            members=m["members"]
        assert members==m["members"]
    for fold,j in enumerate(links):
        expired()
        panel.start(fold)
        m=read(j,p+".json")
        k=8*fold
        rest=members[:k]+members[k+8:]
        assert m==dict(ids=panel.ids,refs=members[k:k+8],rest=rest,observed=panel.ids+rest)
        with np.load(parent_file(j,p+".npz")) as compressed_file,np.load(parent_file(prior[fold],p+".npz")) as validation:
            for size,f in [(s,dense[s]) for s in SIZES]+[(None,compressed_file)]:
                for link in ALL:
                    side=size or 784
                    n=side//14
                    arm=name(size,link) if size else compressed(link)
                    stem=(f"f{fold}." if size else "")+arm+"."
                    s,pt,ix=[f[stem+v] for v in ("s","point","ix")]
                    assert len(s)==len(pt)==len(ix)==len(panel.ids)+56
                    if fold==0 or not size:
                        h,near=f[stem+"third"],f[stem+"near"]
                        np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                        np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,n,model))
                    r=Route(size,max(link)) if size else Route(784,max(link),3,max(link),392,"mean")
                    q=panel.add(arm,s,None,pt,n=n,keep=True,extra=dict(positions=r.depth_cost,pairs=r.attention_cost,
                                lookups=len(link),depth=max(link)))
                    if not size:
                        np.testing.assert_array_equal(s,validation[arm+".s"])
                        np.testing.assert_array_equal(q,validation[arm+".q"])
        panel.compare(tests)


def main():
    batch=parents()[:22]
    native,links,prior=batch[:6],batch[6:14],batch[14:]
    assert [read(j)["side"] for j in native]==list(SIZES)
    assert [read(j)["fold"] for j in links]==list(range(8)) and [read(j)["job"] for j in prior]==links
    for key in ("fit","pool","asset"):
        assert len({read(j)[key] for j in batch[:14]})==1
    assert all(not read(j)["probe"] for j in batch[:14])
    tests=list(plans())
    engine=Review()
    rng=np.random.default_rng(7702)
    results=[]
    for p in P:
        panel=Panel(p,engine)
        model=head(read(links[0])["fit"],p)
        with ExitStack() as stack:
            dense={s:stack.enter_context(np.load(parent_file(j,p+".npz"))) for s,j in zip(SIZES,native,strict=True)}
            collect(panel,native,links,dense,prior,model,tests)
        results.append(panel.finish(rng))
    all_rows,paired=merge(results,tests,"DINO77b")
    table("trials.csv",[{k:r[k] for k in ("contrast","arm","ref","half","half_lo","half_hi","half_other",
          "half_min_loo","half_products","micro","micro_lo","micro_hi","fp","fp_lo","fp_hi","pure","T_half","strict","m14_half")}
          for r in paired])
    save("summary.json",dict(jobs=batch,engine=engine.meta,draws=BOOT,seed=7702,arms=len(all_rows),tests=len(paired),
        design="R30 same item on eight disjoint banks. Size and readout both vary. Cross-grid indices not compared."))


if __name__=="__main__":
    main()
