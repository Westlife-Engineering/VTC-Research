"""DINO64b. Does the B10 signal require spatial compression?"""
from contextlib import ExitStack
import numpy as np
from common import parent_file,save,expired
from contrast.score import P
from reexpand.dense import centers,head
from reexpand.exit_depth import DEPTHS,compressed,supplement
from reexpand.panel import Panel,merge,BOOT
from reexpand.stage import Route
from reviewpath.cpu import Review
from scorecard import parents,read

NATIVE=tuple(Route(s,d) for s in (672,784) for d in DEPTHS)
BACK=(Route(588,12),Route(784,12),*(r for r in compressed(11) if r.k!=294))
NEW=tuple(r for r in compressed()+supplement())


def choices(jobs,fold):
    assert len(jobs)==26
    main=jobs[fold];b=jobs[8+fold];sup=jobs[16+fold]
    x,y=jobs[24:26]
    assert read(main)["fold"]==read(b)["fold"]==read(sup)["fold"]==fold
    assert read(b)["sources"]==read(sup)["sources"]==[main]
    assert read(x)["sources"]==read(y)["sources"]==jobs[:8]
    return {**{r:main for r in BACK},**{r:b for r in compressed()},**{r:sup for r in supplement()},
            **{r:x if r.side==672 else y for r in NATIVE}}


def plans():
    for r in NATIVE:
        if r.stop<11:
            yield "native",r.name,Route(r.side,11).name
    for r in NEW:
        if r.stop==11:
            continue
        ref=Route(784,11,3,11,r.k,r.rep)
        yield "early",r.name,ref.name
        yield "same_depth",r.name,Route(784,r.stop).name
        yield "native11",r.name,Route(784,11).name
        if r.stop==9:
            yield "earlier",r.name,Route(784,10,3,10,r.k,"mean").name
        if r.rep=="mean":
            for depth in (10,11):
                yield "compressed_vs_672",r.name,Route(672,depth).name
    for k,j in ((196,98),(294,196),(392,294)):
        yield "widen",Route(784,10,3,10,k,"mean").name,Route(784,11,3,11,j,"mean").name


def extract(panel,jobs,fold,tests,model,native):
    p=panel.p
    panel.start(fold)
    src=jobs[fold]
    meta=read(src,p+".json")
    assert meta["ids"]==panel.ids
    allroutes=choices(jobs,fold)
    with ExitStack() as stack:
        raw={}
        for job in dict.fromkeys(allroutes.values()):
            if job in native:
                assert read(job,p+".json")==dict(ids=panel.ids,members=meta["rest"][:fold*8]+meta["refs"]+meta["rest"][fold*8:])
                raw[job]=native[job]
            else:
                raw[job]=stack.enter_context(np.load(parent_file(job,p+".npz")))
                if job!=src:
                    assert read(job,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
        support={}
        for r,j in allroutes.items():
            expired()
            f=raw[j]
            prefix=(f"f{fold}." if j in native else "")+r.name+"."
            s,ix,pt=[f[prefix+k] for k in ("s","ix","point")]
            assert len(s)==len(ix)==len(pt)==len(panel.ids)+56
            if j not in native or not fold:
                near,h=f[prefix+"near"],f[prefix+"third"]
                np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,r.side//14,model))
            if r.begin:
                keep=f[prefix+"support"]
                np.testing.assert_array_equal(keep,support.setdefault(r.k,keep))
            # Raster indices cannot be compared across the two grids.
            panel.add(r.name,s,None,pt,n=r.side//14,keep=r in NEW or r in NATIVE,
                      extra=dict(positions=r.depth_cost,pairs=r.attention_cost,depth=r.stop))
    panel.compare(tests)


def main():
    jobs=parents()[:26]
    assert all(not read(j)["probe"] for j in jobs)
    assert [read(j)["side"] for j in jobs[-2:]]==[672,784]
    tests=list(plans())
    assert len(set(tests))==len(tests)
    engine=Review()
    rng=np.random.default_rng(6402)
    batches=[]
    for p in P:
        panel=Panel(p,engine)
        model=head(read(jobs[0])["fit"],p)
        with ExitStack() as stack:
            native={j:stack.enter_context(np.load(parent_file(j,p+".npz"))) for j in jobs[-2:]}
            for fold in range(8):
                extract(panel,jobs,fold,tests,model,native)
        batches.append(panel.finish(rng))
    macro,paired=merge(batches,tests,"DINO64b")
    save("summary.json",dict(jobs=jobs,seed=6402,draws=BOOT,arms=len(macro),pairs=len(paired),engine=engine.meta,
       design="Early readout vs native and equal compression. No raster index comparisons across resolutions."))


if __name__=="__main__":
    main()
