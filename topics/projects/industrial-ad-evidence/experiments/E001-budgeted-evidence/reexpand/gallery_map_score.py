"""DINO74d. Reweight queries only through the choice of an offline reference trajectory."""
from contextlib import ExitStack
import numpy as np
from common import save,parent_file,expired
from contrast.score import P
from reexpand.dense import head,centers
from reexpand.gallery import arm
from reexpand.gallery_maps import PATHS,BANKS,name
from reexpand.native_maps import name as native
from reexpand.native_score import compressed
from reexpand.panel import Panel,merge,BOOT
from reexpand.progressive import key,MODES
from reviewpath.cpu import Review
from scorecard import parents,read,table


def same(bank,t):
    return arm(bank,bank)+"."+compressed(t)


def plans():
    for t in MODES:
        for k in BANKS[1:]:
            yield "bank",name(k,t),name("HL",t)
            yield "query",name(k,t),same(k,t)
            if k!="M392":
                yield "base",name(k,t),same("M392",t)
    for t in ((10,11),(11,12)):
        for k in BANKS:
            yield "two",name(k,t),name(k,(11,))
            yield "plain",name(k,t),same("M392",(11,))


def control(f,fold,tag):
    pre=f"f{fold}.{tag}."
    return f[pre+"s"],f[pre+"q"]


def product(p,jobs,prior,cross,base,engine,rng,tests):
    panel=Panel(p,engine)
    model=head(read(jobs[0])["fit"],p)
    for j in (prior,cross,base):
        assert read(j,p+".json")["ids"]==panel.ids
    with ExitStack() as stack:
        past,paired,nat=[stack.enter_context(np.load(parent_file(j,p+".npz"))) for j in (prior,cross,base)]
        for fold,j in enumerate(jobs):
            expired()
            panel.start(fold)
            m=read(j,p+".json")
            assert m["ids"]==panel.ids and m["observed"]==m["ids"]+m["rest"]
            with np.load(parent_file(j,p+".npz")) as f:
                for t in MODES:
                    for k in BANKS:
                        tag=name(k,t)
                        s,ix,point,h,near=[f[tag+"."+a] for a in ("s","ix","point","third","near")]
                        np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                        np.testing.assert_array_equal(point,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,56,model))
                        q=panel.add(tag,s,None,point,keep=True)
                        if k=="HL":
                            a,b=control(past,fold,key(PATHS["HL"],t))
                            np.testing.assert_array_equal(a,s)
                            np.testing.assert_array_equal(b,q)
                        if t==(11,):
                            a,b=control(paired,fold,arm("HL",k))
                            np.testing.assert_array_equal(a,s)
                            np.testing.assert_array_equal(b,q)
                    for k,root,source in (("HH",past,key(PATHS["HH"],t)),("M392",nat,compressed(t)),("F",nat,native(784,t))):
                        a,b=control(root,fold,source)
                        panel.add(same(k,t),a,q=b)
            panel.compare(tests)
    return panel.finish(rng)


def main():
    batch=parents()[:11]
    jobs=batch[:8]
    prior,cross,base=batch[8:]
    assert [read(j)["fold"] for j in jobs]==list(range(8))
    assert all(not read(j)["probe"] for j in jobs)
    assert [read(j)["jobs"][1] for j in jobs]==read(prior)["jobs"]
    assert [read(j)["jobs"][2] for j in jobs]==read(cross)["jobs"]
    assert all(read(j)["fit"]==read(read(base)["jobs"][0])["fit"] for j in jobs)
    tests=list(plans())
    engine=Review()
    rng=np.random.default_rng(7404)
    groups=[product(p,jobs,prior,cross,base,engine,rng,tests) for p in P]
    all_rows,paired=merge(groups,tests,"DINO74d")
    table("bank.csv",[v for v in paired if v["contrast"]=="bank"])
    save("summary.json",dict(jobs=batch,tests=len(paired),arms=len(all_rows),draws=BOOT,seed=7404,engine=engine.meta,
          design="Keep query HL. Bank changes after B3 leave-one-out. R30, six dev products and eight support subsets."))


if __name__=="__main__":
    main()
