"""DINO22b. Closed-loop work-conserving server with no lookahead."""
from collections import defaultdict

import numpy as np
from common import PRODUCTS, expired, parent_file, product_rows, read_jsonl, save
from flow.simulate import GAPS, P, fifo
from scorecard import parents, read, table


def from_pairs(source,audit):
    status = read(audit)
    assert status["source"]==source and status["exact"]
    rings = defaultdict(list)
    for e in read_jsonl(parent_file(source,"latency.jsonl")):
        if e["phase"]!="warm":
            rings[e["case"],e["phase"],e["product"]].append(e)
    return rings


def trace(rings,case,phase,length,rotation,position):
    pieces = []
    for p in P[rotation:]+P[:rotation]:
        ring = rings[case,phase,p]
        assert len(ring)==100 if case!="dev" else len(ring)>0
        n = (length//100 if case!="dev" else 1)*len(ring)
        assert n>0
        start = 0 if case=="dev" else (rotation*17+P.index(p)*31)%100
        ix = (np.arange(n)+start)%len(ring)
        a = [r["first_ms"] for r in ring]
        b = np.roll([r["second_ms"] for r in ring],1)
        assert [r["ids"][0] for r in ring]==np.roll([r["ids"][1] for r in ring],1).tolist()
        one = np.asarray(a if position=="left" else b)[ix]
        two = np.asarray([r["b2_ms"] for r in ring])[ix]
        two[-1] = -1.   # next product does not share a bank, or horizon reached
        pieces.append(np.stack([one,two]))
    return np.hstack(pieces)


def replay(s,double,gap):
    n = len(s)
    start = np.empty(n)
    finish = np.empty(n)
    first = np.zeros(n,dtype=bool)
    i = 0
    last = 0.
    while i<n:
        now = max(last,gap*i)
        # Only the two oldest arrivals may be paired. The -1 marker is the
        # product boundary. No lookahead into future service times is used.
        if now>=gap*(i+1) and double[i]>=0:
            first[i] = True
            last = now+double[i]
            start[i] = start[i+1] = now
            finish[i] = finish[i+1] = last
            i += 2
        else:
            last = now+s[i]
            start[i] = now
            finish[i] = last
            i += 1
    arrive = gap*np.arange(n)
    second = np.roll(first,1)
    assert not first[-1] and not np.any(first & second)
    assert np.all(start>=arrive) and np.all(np.diff(finish)>=0)
    assert np.all(start[1:][~second[1:]]==np.maximum(arrive[1:],finish[:-1])[~second[1:]])
    assert np.all(first==((start>=arrive+gap)&(double>=0)&~second))
    share = (finish-start)/np.where(first|second,2.,1.)
    np.testing.assert_allclose(share.sum(),s[~(first|second)].sum()+double[first].sum())
    return start-arrive,finish-arrive,share,first


def summarize(w,r,work,first,base,gap):
    delta = r-base
    return dict(batch_items=2*first.mean(),occupied=work.mean(),utilization=work.mean()/gap,
                wait=w.mean(),wait95=np.percentile(w,95),elapsed=(r-w).mean(),
                response=r.mean(),p95=np.percentile(r,95),maximum=r.max(),
                over25=(r>25).mean(),over50=(r>50).mean(),carry=max(0.,r[-1]-gap),
                longer=(delta>1.e-6).mean(),faster=(delta< -1.e-6).mean(),
                worst=delta.max(),late_new=((base<=25)&(r>25)).mean(),
                late_saved=((base>25)&(r<=25)).mean())


def flips(source):
    meta = read(source)
    dev = {r["id"]:r for p in P for r in product_rows(p,"manifest" if p in PRODUCTS else "extension",
                                                      roles=("dev",))["dev"]}
    rows = []
    seen = set()
    for e in read_jsonl(parent_file(source,"latency.jsonl")):
        if e["phase"]!="forward" or e["case"]!="dev":
            continue
        uid = e["ids"][0]
        assert uid not in seen
        seen.add(uid)
        err = e["check"][1][0]
        if not any(err[k] for k in ("gate","alert","peaks")):
            continue
        p = e["product"]
        row = dict(product=p,id=uid,label=dev[uid]["label"],tiny=dev[uid].get("tiny"),**err)
        row["cut"] = read(source,p+".json")["cut"]
        for name in ("b1","b2"):
            flag,seq = e[name][0]
            x = seq[0][0]
            z = x if len(seq)==1 else np.clip((x+seq[1][0])/2,x-1.5,x+1.5)
            row.update({name+"_head":x,name+"_alert":flag,name+"_call":len(seq)>1,
                        name+"_margin":z-row["cut"],name+"_first_peaks":str(seq[0][2][0])})
        rows.append(row)
    assert set(seen)==set(dev)
    table("flips.csv",rows)


def main():
    source,audit,prior,old_audit = parents()[:4]
    assert read(old_audit)["source"]==prior and not read(old_audit)["exact"]
    assert read(old_audit)["uuid"]==read(audit)["uuid"]
    flips(prior)
    rings = from_pairs(source,audit)
    # The head pays extra even in a two-item block that finishes earlier.
    _,reply,_,paired0 = replay(np.array([16.,4.,6.,4.]),np.array([14.,8.,7.,-1.]),8.)
    # At t=16 the items arriving at 8 and 16 have both already arrived.
    assert paired0.tolist()==[False,True,False,False] and reply.tolist()==[16.,16.,8.,4.]
    details = []
    for case,length in (("dev",0),("1",100),("1",1000),("5",100),("5",1000)):
        for phase in ("forward","reverse"):
            expired()
            for rotation in range(len(P)):
                for pos in ("left","right"):
                    s,d = trace(rings,case,phase,length,rotation,pos)
                    for gap in GAPS:
                        w0,r0 = fifo(s[None],np.array([gap]))
                        baseline = r0[0]
                        one = w0[0],baseline,s,np.zeros(len(s),bool)
                        barrier = np.where(d<0,-1.,s+np.roll(s,-1))
                        no_save = replay(s,barrier,gap)
                        assert np.all(no_save[1]>=baseline-1.e-6)
                        paired = replay(s,d,gap)
                        for name,values in (("single",one),("barrier",no_save),("ready",paired)):
                            details.append(dict(case=case,length=length,position=pos,gap=gap,mode=name,
                                         phase=phase,rotation=rotation,n=len(s),
                                         **summarize(*values,baseline,gap)))
    table("streams.csv",details)
    group = defaultdict(list)
    head = ("case","length","position","gap","mode")
    for r in details:
        group[tuple(r[k] for k in head)].append(r)
    rows = []
    for cond,z in group.items():
        assert len(z)==12
        avg = {k:np.mean([r[k] for r in z]) for k in z[0] if k not in (*head,"phase","rotation")}
        rows.append(dict(zip(head,cond,strict=True),**avg,p95_min=min(r["p95"] for r in z),
                         p95_max=max(r["p95"] for r in z)))
    table("backlog.csv",rows)
    save("summary.json",dict(source=source,audit=audit,prior=prior,old_audit=old_audit,
         cases=len(rows),streams=len(details),gaps=GAPS,
         policy="Only same product with both arrived at dispatch. Joint ordered release. No waiting to form a pair.",
         boundary="Measured paired service. Simulated waiting and responses. Cyclic repeated requests."))


if __name__=="__main__":
    main()
