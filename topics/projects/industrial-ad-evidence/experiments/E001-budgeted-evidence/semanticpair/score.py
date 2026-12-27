"""C11b. Controller, temperature sensitivity and signed factorial effects on normal cards."""
from itertools import product
import numpy as np
from common import PRODUCTS,EXPAND,parent_file,read_jsonl,save,expired
from scorecard import parents,read,table,dump_metrics,metric
from semanticpair.cards import CODES,COLOUR,SIGN,TEMP,LABELS,prompt

P = PRODUCTS+EXPAND


def observation(o,side,code,labels):
    logit = np.asarray(o["logits"])
    lp = logit-o["logsum"]
    assert abs(logit[0]-logit[1]-o["gap"])<1.e-6
    np.testing.assert_allclose(o["logprob"],lp,rtol=0,atol=2.e-5)
    answer = tuple(labels[c] for c in LABELS[code])
    expected = side*SIGN[code]
    margin = expected*o["gap"]
    choice = answer[int(expected<0)]
    assert o["first"]==o["top"][0]
    return dict(gap=o["gap"],left=SIGN[code]*o["gap"],margin=margin,
        ok=int(margin>0),tie=int(margin==0),top_token=o["first"],free_ok=int(o["first"]==choice),
        in_pair=int(o["first"] in answer),mass=np.exp(lp).sum(),
        **{f"p{int(t*10)}":1/(1+np.exp(-margin/t)) for t in TEMP})


def observed(run,events,info):
    if info.get("two"):
        from semanticpair.separate import separate_prompt as question
    else:
        question = prompt
    src = info["products"]
    assert [s["product"] for s in src]==list(P)
    ids = {i:s["product"] for s in src for i in s["train"]}
    count = 4 if info["selection"] else 12
    assert len(ids)==count*6
    assert len(events)==len(ids)*len(info["choices"])*2
    assert len({(r["id"],r["side"],r["k"],r["order"]) for r in events})==len(events)
    entries = []
    for r in events:
        assert ids[r["id"]]==r["product"] and r["order"] in (1,-1)
        assert [r["side"],r["k"]] in info["choices"]
        assert r["redblue"]==20*r["k"] and abs(r["y_code"])<.2
        for w,code in product(COLOUR,CODES):
            key = w+"."+code
            assert info["protocol"]["questions"][key]==question(w,code)
            side = r["order"]*(1 if w=="red" else -1)
            val = observation(r["obs"][key],side,code,info["protocol"]["labels"])
            entries.append(dict(product=r["product"],id=r["id"],side=r["side"],k=r["k"],
                order=r["order"],word=w,code=code,**val))
    assert len(entries)==info["queries"]
    return entries


def stats(entries):
    def avg(key):
        return np.mean([g[key] for g in entries])
    return dict(n=len(entries),**{k:avg(k) for k in
                 ("ok","tie","gap","left","margin","p5","p10","p20","mass","in_pair","free_ok")})


def panel(entries):
    out = {}
    for code in CODES:
        x = [r for r in entries if r["code"]==code]
        out[code] = np.mean([e["ok"] for e in x])
    q = {(e["id"],e["order"],e["word"],e["code"]):e for e in entries}
    ident = list(dict.fromkeys(e["id"] for e in entries))
    assert len(entries)==len(ident)*12
    v = np.array([[[[q[i,o,w,c]["gap"] for c in CODES] for w in COLOUR] for o in (1,-1)] for i in ident])
    # Raw logit difference in presented answer order. True answer flips
    # for each of three independent binary factors.
    gap = v[...,:2]
    sign = np.array([1,-1])
    odd = gap*sign[:,None,None]*sign[None,:,None]*sign[None,None,:]
    raw = gap*sign[None,None,:]
    out.update(accuracy=float((odd>0).mean()),all8=float((odd>0).all((1,2,3)).mean()),
        lr4=float((v[...,2]*sign[:,None]*sign[None,:]>0).all((1,2)).mean()),
        flip_right=float((odd>0).all(-1).mean()),flip=float((gap[...,0]*gap[...,1]<0).mean()),
        switch_right=float((odd>0).all(-2).mean()),swap_right=float((odd>0).all(-3).mean()),
        bias=float(gap.mean()),side_bias=float(raw.mean()),signal=float(odd.mean()),
        follows_red=float((raw*sign[:,None,None]).mean()),free_signal=float((v[...,2]*sign[:,None]*sign[None,:]).mean()))
    out["passed"] = int(out["accuracy"]>=.85 and min(out["AB"],out["BA"])>=.75 and
                         out["flip_right"]>=.70 and out["all8"]>=.50)
    return out


def main():
    run = parents()[0]
    info = read(run)
    events = read_jsonl(parent_file(run,"events.jsonl"))
    rows = observed(run,events,info)
    summary = []
    cross = []
    for side,k in info["choices"]:
        expired()
        pool = [r for r in rows if r["side"]==side and r["k"]==k]
        for p in ("all",*P):
            subset = [e for e in pool if p=="all" or e["product"]==p]
            line = dict(arm=f"s{side}.k{k}",side=side,k=k,product=p,**panel(subset))
            summary.append(line)
            if p=="all":
                print(line,flush=True)
            for w,c,o in product((*COLOUR,"all"),(*CODES,"both","all"),(0,1,-1)):
                group = [e for e in subset if (w=="all" or e["word"]==w)
                         and (c=="all" or c==e["code"] or (c=="both" and e["code"]!="LR"))
                         and (o==0 or e["order"]==o)]
                cross.append(dict(side=side,k=k,product=p,word=w,code=c,order=o,**stats(group)))
    chosen = sorted((r["side"],r["k"]) for r in summary if r["product"]=="all" and r["passed"])
    table("panel.csv",summary)
    table("cross.csv",cross)
    table("items.csv",rows)
    dump_metrics([metric("C11b","trainfit-only",r["arm"],"ab_rate",r["accuracy"],"fraction","panel.csv")
                  for r in summary if r["product"]=="all"])
    save("summary.json",dict(source=run,selection=info["selection"],queries=len(rows),protocol=info["protocol"],
        selected=chosen[0] if chosen else None,passed=bool(chosen),choices=chosen,
        rule="Minimum size, then minimum amplitude. Accuracy>=85%, min AB/BA>=75%, joint flip>=70%, all eight>=50%."))
if __name__=="__main__":
    main()
