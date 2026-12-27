"""C11e. Fully paired audit. Only this post-hoc pass reads the visible mask."""
from itertools import product
import sys
import numpy as np
from common import PRODUCTS,EXPAND,save,parent_file,read_jsonl,expired
from scorecard import read,parents,metric,dump_metrics,table
from vision.analyze import reduce
from evidence.verify import load_map,mask_cells
from semanticpair.design import WORDS,CODES,SHADES,blind_order
from semanticpair.listing import definitions
from semanticpair.extract import responses,question_effects

P = PRODUCTS+EXPAND
LOCS = ("hot","mirror")
R = ("single","reverse","recode","both","swap","swap_rev","balanced")
SINGLE = R[:4]
SCOPES = ("visible","near","hot_hit","hot_miss","near_hit","normal","u_first","u_second")


def collect(run):
    from bias.exchange import propose,pair_table
    info = read(run)
    labels = info["protocol"]["labels"]
    assert info["protocol"]["questions"]==definitions(WORDS,CODES) and info["checks"]==8
    choice,base,source = info["parents"][:3]
    assert "LR.p.raw" in read(choice)["passed"] and read(base,"design.json")["source"]==source
    p,side,rows,h,g,names,heat = load_map(source)
    assert side==392 and p==info["product"] and p in P
    sets = rows+h
    prior = read_jsonl(parent_file(base,"predictions.jsonl"))
    events = read_jsonl(parent_file(run,"events.jsonl"))
    ix = {(r["j"],r["loc"],r["shade"],r["order"]):r for r in events}
    assert len(ix)==len(events)==16*info["n"] and info["queries"]==8*len(events)
    scores = {k:heat[:,names.index(str(k)+".raw.eight")] for k in (16,20)}
    tb = pair_table(rows,h,g)
    result = []
    for j,(kind,a,b) in enumerate(tb):
        if info["smoke"] and j not in (0,len(tb)-1):
            continue
        old = prior[j]
        src = scores[16]
        ids = [sets[i]["id"] for i in (a,b)]
        wins,shift = propose(src[a],src[b])
        assert (wins,shift)==(old["windows"],old["translated"])
        assert (j,ids,kind)==(old["i"],[old["a"],old["b"]],old["kind"])
        assert [raw["b20"] for raw in old["raw"]]==list(reduce(scores[20][[a,b]],2))
        order = blind_order(ids)
        assert order==-blind_order(ids[::-1])
        meta = dict(product=p,j=j,kind=kind,u=ids[0],v=ids[1],order=order,translated=int(shift))
        if kind=="visibility":
            assert sets[b]["matched_id"]==sets[a]["id"]
            counts = mask_cells([sets[a]],14)[0]
            meta.update(near=int(sets[b]["time_gap"]<=300),tiny=int(sets[a]["tiny"]))
            for loc in LOCS:
                num = counts[wins[loc]].sum()
                meta[loc+"_hit"] = int(num>0)
                meta[loc+"_coverage"] = num/counts.sum()
        for loc in LOCS:
            win = wins[loc]
            direct = {}
            for k,mat in scores.items():
                for name,v in (("window",mat[:,win]),("image",mat)):
                    gap = reduce(v[[a,b]],2)
                    direct[f"b{k}.{name}"] = gap[0]-gap[1]
            direct["lm.image"] = old["raw"][0]["lm"]-old["raw"][1]["lm"]
            hashes = None
            for shade,offset in SHADES.items():
                batch = [ix[j,loc,shade,o] for o in (order,-order)]
                s = batch[0]
                if hashes is None:
                    hashes = s["hashes"]
                for o,r in zip((order,-order),batch):
                    assert (r["product"],r["kind"],r["ids"],r["primary"])==(p,kind,ids,o==order)
                    assert (r["window"],r["translated"],r["offset"],r["hashes"])==(win,shift,offset,hashes)
                    assert len(r["obs"])==8 and r["delta_rgb"]==s["delta_rgb"]
                rb = s["redblue"]
                dr,dg,db = s["delta_rgb"]
                if shade=="base":
                    chroma_base = np.array(s["delta_rgb"])
                if shade in ("plus","minus"):
                    assert np.allclose(np.array(s["delta_rgb"])-chroma_base,offset*np.array([10,-2,-10]))
                z = responses(batch,labels)
                record = dict(**meta,loc=loc,shade=shade,dr=dr,dg=dg,db=db,rb=rb,**direct,
                              **question_effects(z))
                for word,answers in z.items():
                    record.update({word+"."+q:x for q,x in answers.items()})
                result.append(record)
    assert len(result)==info["n"]*8
    return result


def selected(m,scope):
    if m["kind"]=="normal":
        return scope=="normal"
    return dict(visible=True,near=m["near"],hot_hit=m["hot_hit"],hot_miss=not m["hot_hit"],
                near_hit=m["near"] and m["hot_hit"],normal=False,
                u_first=m["order"]==1,u_second=m["order"]==-1)[scope]


def win(s):
    return dict(win=int((s>0).sum()),tie=int((s==0).sum()),loss=int((s<0).sum()),
                mean=float(s.mean()),median=float(np.median(s)))


def bootstrap(product_names):
    # Same pair draw for every arm after alignment, stratified on product.
    rng = np.random.default_rng(3011)
    names = np.asarray(product_names)
    return np.hstack([rng.choice(np.flatnonzero(names==p),size=(4096,int((names==p).sum())))
                      for p in P if (names==p).any()])


def ci(x,b):
    return np.quantile(x[b].mean(1),[.025,.975]).tolist()


def summarize(rows,scope,p,out):
    keys = [(r["product"],r["j"]) for r in rows if r["loc"]=="hot" and r["shade"]=="rgb"]
    n = len(keys)
    if n==0:
        return
    base = dict(scope=scope,product=p,n=n)
    idx = {(r["product"],r["j"],r["loc"],r["shade"]):r for r in rows}
    assert len(idx)==len(rows)==n*8 and len(set(keys))==n
    def get(q,l="hot",s="rgb"):
        return np.array([idx[a,j,l,s][q] for a,j in keys],dtype=float)
    def emit(panel,**data):
        out.setdefault(panel,[]).append(dict(**base,**data))
    B = bootstrap([k[0] for k in keys]) if p=="all" else None
    def effect(name,v):
        bounds = ci(v,B) if B is not None else (None,None)
        emit("effects",arm=name,lo=bounds[0],hi=bounds[1],**win(v))
    for arm in ("defective.single","defective.balanced","quality.balanced","b20.window"):
        effect(arm+".wins",(get(arm)>0).astype(float))
    effect("single.minus.b20.window",(get("defective.single")>0).astype(float)-(get("b20.window")>0))
    effect("single.minus.mirror",(get("defective.single")>0).astype(float)-(get("defective.single","mirror")>0))
    for loc in LOCS:
        def gap(q,s="rgb"):
            return get(q,loc,s)
        if loc=="hot":
            for arm in ("defective.single","normal.single","quality.single","quality.balanced",
                        "colour.balanced","red.balanced","blue.balanced"):
                effect(arm+".hot.minus.mirror",gap(arm)-get(arm,"mirror"))
        for arm in ("b16.window","b20.window","b16.image","b20.image","lm.image"):
            emit("direct",loc=loc,arm=arm,**win(gap(arm)))
        for word in WORDS:
            for readout in (*R,"free","unanimous"):
                x = gap(word+"."+readout)
                emit("answers",loc=loc,word=word,readout=readout,
                     mass=gap(word+".mass").mean(),**win(x))
            u = np.stack([gap(word+"."+k) for k in SINGLE])
            d = u*np.array([1,-1,-1,1])[:,None]*gap("order")
            emit("binding",loc=loc,word=word,agree_order=int((u[0]*u[1]>0).sum()),
                 agree_label=int((u[0]*u[2]>0).sum()),all_first=int((u>0).all(0).sum()),
                 all_second=int((u<0).all(0).sum()),any_tie=int((u==0).any(0).sum()),
                 choose_left=int((d[0]>0).sum()),choose_presented_first=int((u[0]*gap("order")>0).sum()),
                 **{"mass":gap(word+".mass").mean()})
        for name,(first,second) in (("quality",("defective","normal")),("colour",("red","blue"))):
            for reader in R:
                x,z = gap(first+"."+reader),gap(second+"."+reader)
                d = (x-z)/2
                assert np.array_equal(d,gap(name+"."+reader))
                natural = gap("rb")
                emit("opposites",loc=loc,dimension=name,reader=reader,
                     positive=int(((x>0)&(z<0)).sum()),negative=int(((x<0)&(z>0)).sum()),
                     both_first=int(((x>0)&(z>0)).sum()),both_second=int(((x<0)&(z<0)).sum()),
                     unresolved=int(((x==0)|(z==0)).sum()),natural_rb=int((d*natural>0).sum()),
                     common=((x+z)/2).mean(),**win(d))
                if reader in ("single","balanced"):
                    for temp in (5,10,20):
                        emit("temperature",loc=loc,dimension=name,reader=reader,temperature=temp/10,
                             **win(gap(name+"."+reader+".t"+str(temp))))
        for arm in ("red.single","blue.single","defective.single","normal.single",
                    "quality.single","colour.single","quality.balanced","colour.balanced"):
            raw,zero,plus,minus = [gap(arm,k) for k in SHADES]
            rb = gap("rb")
            b1,b2 = gap("rb","plus"),gap("rb","minus")
            emit("tint",loc=loc,arm=arm,raw=int((raw>0).sum()),base=int((zero>0).sum()),
                 plus=int((plus>0).sum()),minus=int((minus>0).sum()),
                 compress_flip=int((raw*zero<0).sum()),tint_flip=int((plus*minus<0).sum()),
                 plus_minus=int(((plus>0)&(minus<0)).sum()),minus_plus=int(((plus<0)&(minus>0)).sum()),
                 rb_both=int(((b1>0)&(b2<0)).sum()),rb_raw=int((rb>0).sum()),
                 rb_zero=int((rb==0).sum()),rb_abs=np.abs(rb).mean(),
                 raw_mean=raw.mean(),base_mean=zero.mean(),plus_mean=plus.mean(),minus_mean=minus.mean(),
                 **win((plus-minus)/2))
            if loc=="hot":
                effect(arm+".tint",(plus-minus)/2)
        # Paired pass criteria separate one answer, reversed order and full joint response.
        def all_pos(seq):
            return (np.stack(seq)>0).all(0)
        for name,reads in (("single",("single",)),("orders",("single","reverse")),("headers",("single","recode")),("cross",SINGLE)):
            def direction(k):
                return all_pos([gap("defective."+q,k) for q in reads])
            def opposed(k):
                return all_pos([-gap("normal."+q,k) for q in reads])
            def injected(arm,k,z):
                return all_pos([z*gap(arm+"."+q,k) for q in reads])
            rgb = direction("rgb")
            rev = opposed("rgb")
            keep = direction("plus")&direction("minus")
            keep_rev = opposed("plus")&opposed("minus")
            tint = (injected("red","plus",1)&injected("red","minus",-1)
                    &injected("blue","plus",-1)&injected("blue","minus",1))
            emit("joint",loc=loc,reader=name,defective=int(rgb.sum()),normal_rev=int(rev.sum()),
                 opposite=int((rgb&rev).sum()),tints=int(tint.sum()),retain_both_tints=int(keep.sum()),
                 both_quality_tints=int((keep&keep_rev).sum()),
                 rgb_quality_with_tints=int((rgb&rev&tint).sum()),
                 all_tints=int((rgb&rev&keep&keep_rev&tint).sum()))
        if loc=="hot":
            for reader in ("single","balanced"):
                d,e="quality."+reader,"colour."+reader
                # Separate visibility-sensitive and injected-colour-sensitive responses.
                effect("quality.minus.colour.hotminusmirror."+reader,
                       (gap(d)-get(d,"mirror"))-(gap(e)-get(e,"mirror")))
                effect("quality.minus.colour.tint."+reader,
                       ((gap(d,"plus")-gap(d,"minus"))-(gap(e,"plus")-gap(e,"minus")))/2)
        for shade in SHADES:
            for arm in ("red.single","blue.single","red.balanced","blue.balanced",
                        "colour.single","colour.balanced"):
                d = gap(arm,shade)
                target = gap("dr",shade) if arm.startswith("red") else (
                         gap("db",shade) if arm.startswith("blue") else gap("rb",shade))
                emit("natural",loc=loc,arm=arm,shade=shade,
                    neutral=int((target==0).sum()),u_larger=int((target>0).sum()),
                    **win(np.sign(target)*d))
        if loc=="hot":
            for arm in ("b16.window","b20.window","b20.image","lm.image","quality.single",
                        "quality.balanced","defective.swap","defective.balanced"):
                a,b = gap("defective.single")>0,gap(arm)>0
                emit("paired",other=arm,both=int((a&b).sum()),only_single=int((a&~b).sum()),
                     only_other=int((~a&b).sum()),neither=int((~a&~b).sum()))


def main():
    runs = parents()
    records = []
    partial = "--partial" in sys.argv
    for run in runs:
        expired()
        if not partial:
            assert not read(run)["smoke"]
        records.extend(collect(run))
    primary = [r for r in records if (r["shade"],r["loc"])==("rgb","hot")]
    n = len(primary)
    assert len({x[k] for x in primary for k in ("u","v")})==2*n
    if not partial:
        assert n==286 and len(runs)==6 and set(r["product"] for r in primary)==set(P)
        assert sum(r.get("near",0) for r in primary)==163 and sum(r.get("hot_hit",0) for r in primary)==89
        assert sum(r["kind"]=="visibility" for r in primary)==172
    out = {}
    for scope,p in product(SCOPES,("all",*P)):
        if p!="all" and scope not in ("visible","normal"):
            continue
        summarize([r for r in records if (p=="all" or r["product"]==p) and selected(r,scope)],scope,p,out)
    table("paired-items.csv",records)
    for panel,entries in out.items():
        table(panel+".csv",entries)
    key = [r for r in out["answers"] if r["loc"]=="hot" and r["product"]=="all"
           and r["word"]=="defective" and r["readout"]=="single"]
    dump_metrics([metric("C11e",r["scope"],"hot.defective.single","choose_first",
                         r["win"],"pairs","answers.csv") for r in key])
    save("summary.json",dict(partial=partial,runs=runs,primary=key,n=n,
         definition="Single on hot RGB with fixed header and independent hashed order. First source V or placebo U. No calibration.",
         panels=list(out),totals={k:len(v) for k,v in out.items()}))


if __name__=="__main__":
    main()
