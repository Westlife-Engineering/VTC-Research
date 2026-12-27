"""Check action-level conditioning, template splits and two-view validation by unique edit."""
import numpy as np
import pandas as pd
from common import OUT, expired, parent_file, save
from actionvalue.signals import corpus, labels
from actionvalue.signals import mixed
from subpatch.features import quantize
from actionvalue.opportunity import share
from actionvalue.score import timing
from semanticpair.review_local import choices
from reviewpath.cpu import Review
from contrast.score import P
from dose.rise_score import quota
from scorecard import parents, read

CUT = 64 / np.sqrt(np.pi)
RULES = ("local_net","local_failure","local_success","local_damage","local_mismatch","local_shuffle",
         "local_continuous","local_shortfall","coarse_net","coarse_failure","coarse_mismatch","display","weak","gap")


def check(p, d, model, engine):
    u = d["synthetic"]
    idx = u["idx"]
    n = len(idx)
    count = np.zeros(n, int)
    sums = np.zeros((n, 6))
    source = np.empty((400, 384))
    source.fill(np.nan)
    local = u["hidden"].reshape(n, 11, -1)
    a, b = 0, 0
    with np.load(parent_file(model,p+".pred.npz")) as f, np.load(parent_file(model,p+".weights.npz")) as cfg:
        keys = f["names"].tolist()
        for j in range(4):
            expired()
            sub = np.flatnonzero(idx // 60 % 2 != j % 2)
            tag = f"j{j}."
            w, bias = cfg[tag+"vh"], cfg[tag+"offset"]
            ix, x, y = labels(d, w, bias, idx // 60 % 2 != j % 2, engine)
            np.testing.assert_array_equal(ix, f["held_id"][a:a+len(ix)])
            np.testing.assert_array_equal(y, f["held_truth"][a:a+len(ix)])
            old, mix = mixed(u["sites"][sub],u["z"][sub],quantize(local[sub] @ w + bias))
            for i, k in enumerate(sub):
                sites = u["sites"][k]
                source[sites] = local[k, :, :384]
                opt, _ = choices(str(k),sites[:2],u["z"][k],source,w,bias)
                s = opt["options"]["ray.vh" if x[i,2] else "top.vh"]
                assert old[i].tolist() == [opt["first"],opt["options"]["old"]]
                assert mix[i].tolist() == [opt["first"],s]
                yx = np.subtract(divmod(opt["first"],300),divmod(s,300))
                assert abs(np.linalg.norm(yx)*1024/300 - x[i,3]) < 1.e-10
                source[sites] = np.nan
                b += 1
            a += len(ix)
            assert set(ix // 60 % 4).isdisjoint({j,j^2})
            v = x @ cfg[tag+"local_w"] + cfg[tag+"local_b"]
            np.testing.assert_allclose(v, f["held_predict"][a-len(ix):a,:v.shape[1]],atol=1.e-10,rtol=0.)
            before, after = (y[:,:2] >= .5).T
            sums[sub] += np.column_stack([~before & after, before & ~after, ~before,x[:,3],-x[:,0],-x[:,1]]) / 2
            count[sub] += 1
        assert np.all(count == 2) and a == b == 2*n
        win, lose, fail, display, weak, gap = sums.T
        pred = dict(zip(keys, f["held"].T, strict=True))
        pred.update(display=display, weak=weak, gap=gap)
        for i in range(len(keys)):
            pred0 = np.zeros(n)
            np.add.at(pred0, idx.searchsorted(f["held_id"]), f["held_predict"][:, i]/2)
            np.testing.assert_array_equal(pred0,f["held"][:,i])
    rows = []
    for key,s in pred.items():
        for k in (4,2):
            sel = share(s, (len(s)+k//2)//k)
            rows.append(dict(product=p,key=key,den=k,n=n,slots=sel.sum(),wins=win.sum(),losses=lose.sum(),
                             failure=fail.sum(),discordant=((win==.5)|(lose==.5)).sum(),
                             net=sel@(win-lose),up=sel@win,down=sel@lose,failed=sel@fail,random=sel.mean()*(win-lose).sum()))
    return rows


def real(model, replay, timed, transfer):
    v = pd.read_csv(parent_file(replay,"events.csv"),float_precision="round_trip")
    v = v[v["mode"]=="high11"].reset_index(drop=True)
    times = timing(timed, v)
    subset = v.eligible.to_numpy()
    x = v[subset]
    prod = x["product"].to_numpy()
    names = []
    for p in P:
        with np.load(parent_file(model,p+".pred.npz")) as z:
            a = pd.DataFrame(z["real"].mean(0),columns=z["names"],index=z["ids"])
            names.append(a)
    s = pd.concat(names)
    assert s.index.tolist() == x.id.tolist()
    d = x.distance.to_numpy()
    s["display"] = d
    s["weak"] = -x.margin.to_numpy()
    s["gap"] = -x.gap.to_numpy()
    s["fixed"] = (d > CUT).astype(float)
    comparison = pd.read_csv(parent_file(transfer,"transfer.csv"))
    comparison = comparison.query("mode=='high11' & area==2048 & style=='geometry'").set_index(["rule","budget"])
    t = x.tiny.to_numpy()
    fp = ~x.label.to_numpy()
    a = (x.before_geometry_2048.to_numpy() >= .5).astype(int)
    b = (x.after_geometry_2048.to_numpy() >= .5).astype(int)
    net = t * (b-a)
    delta = t * (x.after_geometry_2048 - x.before_geometry_2048).to_numpy()
    geom = np.digitize(d,[25.6,CUT,51.2],right=True)
    identity = np.array([P.index(p) for p in prod])
    strata = dict(product=identity,distance=identity*4+geom,failure=2*identity+a,
                  size_state=4*identity+t*2+a)
    def totals(w):
        return dict(k=w.sum(),fp=w@fp,fail=w@(t & (a==0)),success=w@(t & (a==1)),
                    up=w@(net>0),down=w@(net<0),gain=w@net,delta=w@delta,all_gain=w@(b-a))
    by = []
    for p in list(P)+["all"]:
        use = (prod == p) if p!="all" else np.ones(len(x),bool)
        for j in range(4):
            by.append(dict(product=p,bin=j,**totals((use&(geom==j)).astype(float))))
    pd.DataFrame(by).to_csv(OUT/"distance.csv", index=False)
    rows, cases = [], []
    for key in RULES+("fixed","all","none"):
        for budget,den in (("quarter",4),("half",2)):
            if key in ("fixed","all","none"):
                if den == 2:
                    continue
                w = dict(fixed=s.fixed.to_numpy(),all=np.ones(len(x)),none=np.zeros(len(x)))[key]
                budget = "fixed"
            else:
                w = np.zeros(len(x))
                for p in P:
                    use = prod == p
                    w[use] = share(s[key].to_numpy()[use], (use.sum()+den//2)//den)
                assert abs(w@net-comparison.loc[(key,budget),"gain"])<1.e-10
            bypass = np.zeros(len(v))
            bypass[subset] = w
            z = times["weak"] + bypass[None]*(times["high11"]-times["weak"])
            blend = []
            for p in P:
                u = (v["product"]==p).to_numpy()
                y = v.label.to_numpy()
                blend.append(.99*z[:,u & ~y].mean()+.01*z[:,u & y].mean())
                cases.append(dict(rule=key,budget=budget,product=p,**totals(w*(prod==p))))
            out = dict(rule=key,budget=budget,**totals(w),dev=z.mean(),one_pc=np.mean(blend))
            for name,st in strata.items():
                expected = sum(w[st==k].sum()*net[st==k].mean() for k in np.unique(st))
                tail = None
                if not np.any((w>0)&(w<1)):
                    e,tail = quota(net,w>0,st)
                    assert abs(expected-e)<1.e-10
                out[name+"_e"] = expected
                out[name+"_ge"] = tail
            rows.append(out)
    pd.DataFrame(rows).to_csv(OUT/"conditional.csv",index=False)
    pd.DataFrame(cases).to_csv(OUT/"conditional_by.csv",index=False)


def main():
    model,replay,timed,transfer = parents()[:4]
    assert read(transfer)["model"]==model
    jobs = read(model)["inputs"]
    engine = Review()
    audit = pd.read_csv(parent_file(model,"audit.csv"))
    assert (audit.self_pairs==0).all()
    for r in audit.itertuples():
        seeds = np.array(list(map(int,r.seeds.split("."))))
        if r.test:
            assert r.product == r.held and np.all(seeds%2 != r.round%2)
        else:
            assert r.product != r.held and np.all(seeds%4 == (r.round^2))
    rows = []
    for p,job in zip(P,jobs[:6],strict=True):
        assert read(job)["product"] == p
        d = corpus(job, jobs[6])
        rows.extend(check(p,d,model,engine))
        print(p,flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(OUT/"unique_by.csv", index=False)
    t = f.drop(columns="product").groupby(["key","den"]).sum()
    t.to_csv(OUT/"unique.csv")
    assert t.n.nunique()==1 and t.n.iloc[0]==2104
    real(model,replay,timed,transfer)
    save("summary.json",dict(checked=4208,templates=2104,real=168,cut=CUT,inputs=parents()))


if __name__ == "__main__":
    main()
