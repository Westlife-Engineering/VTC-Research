"""D42c. One paired value per object. Labels only define reporting strata."""
import numpy as np
import pandas as pd
from common import OUT, parent_file, expired, save
from scorecard import read,parents
from contrast.score import P
from residualtest.measure import arm_id, annotation, inside
from residualtest.swap import assign


def validate(job,p,base):
    bit = read(job)["parity"]
    order = np.load(parent_file(job,p+".rank.npy")).astype(int)
    np.testing.assert_array_equal(np.sort(order,axis=1),np.broadcast_to(np.arange(784),order.shape))
    with np.load(parent_file(job,p+".npz")) as f:
        p2 = np.concatenate([f["ref"],f["fine"]]).astype(int)
    with np.load(parent_file(base,p+".npz")) as f:
        orig = np.concatenate([f["ref"],f["fine"]]).astype(int)
    def patches(x):
        start = (x//28)*112+(x%28)*2
        return np.sort((start[:,:,None]+np.array([0,1,56,57])).reshape(len(x),-1),axis=1)
    np.testing.assert_array_equal(p2,patches(order[:,bit::2]))
    np.testing.assert_array_equal(orig,patches(order[:,:392]))
    with np.load(parent_file(job,p+".assignment.npz")) as f:
        first = f["first"].astype(int)
        stats = f["stats"]
        links = f["links"].astype(int)
    np.testing.assert_array_equal(first,
                                  np.sort((order[:,1-bit::2]//28)*112+(order[:,1-bit::2]%28)*2,axis=1))
    for i,x in enumerate(first):
        np.testing.assert_array_equal(links[i],assign(stats[i],x[:,None]+np.array([0,1,56,57])))
    return order,p2


def verify(p,jobs,summary,base):
    old = read(jobs[0],p+".json")
    assert old == read(jobs[1],p+".json")==read(base,p+".json")
    rows,g,tc = annotation(p,old)
    n = len(rows)
    z,s = validate(jobs[0],p,base)
    w,t = validate(jobs[1],p,base)
    np.testing.assert_array_equal(z,w)
    np.testing.assert_array_equal(np.sort(np.c_[s,t],1),np.broadcast_to(np.arange(3136),(len(s),3136)))
    active = np.zeros((len(rows),3136),bool)
    active[np.arange(n)[:,None],s[8:8+n]] = True
    majority = np.zeros(n,int)
    for j,mask in tc.items():
        majority[j] = 2*active[j,inside(mask)].sum()-len(mask)
    assert list(sorted(tc)) == list(g["pos"])
    a = []
    for job in jobs:
        with np.load(parent_file(summary,arm_id(p,read(job)))) as f:
            a.append({k:f[k] for k in f})
    pos = g["pos"]
    np.testing.assert_allclose(a[0]["prop"][pos]+a[1]["prop"][pos],1,atol=1.e-12,rtol=0)
    np.testing.assert_array_equal(np.sign(a[0]["prop"][pos]-.5),np.sign(majority[pos]))
    output = []
    for j in g["pos"]:
        # The primary comparison omits exact ties. Their separate table includes both sides.
        side = int(majority[j]>0)
        for bit in (0,1):
            e = a[bit]
            label = "tie" if not majority[j] else ("high" if bit==side else "low")
            for stop in (11,12):
                for rule in ("new","fixed"):
                    orig = str(stop)+"OO."+rule+"."
                    start = bool(e[orig+"alarm"][j])
                    before = e[orig+"area"][j]
                    sig = e[orig+"s"][:16].std()
                    for mode in read(jobs[0])["modes"]:
                        key = str(stop)+mode+"."+rule+"."
                        v = e[key+"area"][j]
                        alert = bool(e[key+"alarm"][j])
                        diff = (e[key+"s"][j]-e[orig+"s"][j])/sig
                        first = int(start and before>=.5)
                        end = int(alert and v>=.5)
                        output.append(dict(product=p,id=rows[j]["id"],tiny=bool(rows[j]["tiny"]),bit=bit,group=label,
                          mode=mode,peak=rule,stop=stop,inside=e["prop"][j],s_change=diff,base_alert=int(start),
                          alert=int(alert),class_gain=int(alert)-int(start),base=first,final=end,gain=end-first,
                          up=int(end>first),down=int(end<first),pure=int(v>=.5),pure_gain=int(v>=.5)-int(before>=.5),
                          coverage=v,change=v-before,joint=v*alert-before*start))
    return output,len(s)


def main():
    report,base=parents()[:2]
    jobs = read(report)["inputs"][:2]
    assert [read(j)["parity"] for j in jobs]==[0,1]
    allrows = []
    checks = 0
    for p in P:
        expired()
        rows,n = verify(p,jobs,report,base)
        allrows.extend(rows)
        checks+=n
        print(p,n,flush=True)
    assert checks==822
    frame = pd.DataFrame(allrows)
    frame.to_csv(OUT/"events.csv",index=False)
    keys=["mode","stop","peak","group"]
    groups = []
    effects = []
    for tag,f in (("tiny",frame[frame.tiny]),("all",frame)):
        sample = f[f.group=="high"].drop_duplicates("id").sort_values("id")
        assert len(sample)>0
        rng = np.random.default_rng(42023)
        bootstrap = np.zeros((4096,len(sample)),dtype=np.int32)
        for pool in sample.groupby(["product","tiny"]).indices.values():
            bootstrap[:,pool] = rng.multinomial(len(pool),np.ones(len(pool))/len(pool),size=4096)
        g = f.groupby(keys)
        x = g[["alert","class_gain","base","final","gain","up","down","pure","pure_gain"]].sum()
        x["cases"] = g.size()
        x["unique"] = g.id.nunique()
        for key in ("inside","coverage","change","joint","s_change"):
            x[key] = g[key].mean()
        groups.append(x.assign(scope=tag).reset_index())
        # Matched high-minus-low changes. Product ranges use only development strata.
        for key,chunk in f[f.group!="tie"].groupby(keys[:-1]):
            sort = lambda u:chunk[chunk.group==u].sort_values("id")
            left,right = sort("high"),sort("low")
            assert len(left)==left.id.nunique() and left.id.tolist()==right.id.tolist()
            assert sample.id.tolist()==left.id.tolist()
            rec = dict(zip(keys[:-1],key),scope=tag,n=len(left))
            for field in ("gain","pure_gain","class_gain","change","joint"):
                d = left[field].to_numpy()-right[field].to_numpy()
                rec[field+"_sum"]=d.sum()
                rec[field+"_avg"]=d.mean()
                rec[field+"_lo"],rec[field+"_hi"]=np.percentile(bootstrap@d,[2.5,97.5])
                rec[field+"_negative"]=int((d<0).sum())
                rec[field+"_positive"]=int((d>0).sum())
                diff = [d[left["product"].to_numpy()==p].sum() for p in P]
                rec[field+"_min5"] = min(d.sum()-v for v in diff)
                rec[field+"_max5"] = max(d.sum()-v for v in diff)
            effects.append(rec)
    pd.concat(groups,ignore_index=True).to_csv(OUT/"exposure.csv",index=False)
    pd.DataFrame(effects).to_csv(OUT/"contrasts.csv",index=False)
    save("summary.json",dict(inputs=parents(),layouts=checks,all_objects=frame.id.nunique(),
         micro=frame[frame.tiny].id.nunique(),ties=frame[frame.group=="tie"].id.nunique()))


if __name__=="__main__":
    main()
