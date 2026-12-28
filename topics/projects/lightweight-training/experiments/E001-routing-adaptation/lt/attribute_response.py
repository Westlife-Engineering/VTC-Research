"""Attribute response on ordinary dev1/dev2 menus. Keep B1, B4 and prompt controls separate."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import field_order as fo, swap_score as swap
from .control_score import digest, load_panels, read, stable
from .score import bootstrap, interval
from .score_io import check, NONE

EXP = Path(__file__).resolve().parents[1]
DEV = ("dev1", "dev2")
DUAL = (*DEV, "dev1_rev", "dev2_rev")
ATTRS = ("type", "loc")


def collect(root, dirs):
    from tokenizers import Tokenizer
    files, runs, panels = [], [], {}
    td = digest(fo.TOKENIZER)
    check(td == read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0], "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    shared, weights, signatures, records = {}, {}, {}, {}
    replay = []
    for d in dirs:
        check(d.parent == root/"runs", "expected an absolute registered run directory")
        card = EXP/"results/runs"/(d.name+".json")
        reg = read(card)
        check(reg["status"] == read(d/"exit.json")["status"] == "passed"
              and reg["config_hash"] == digest(d/"config.json")
              and reg["evidence"][0]["sha256"] == digest(d/"evidence.json"), "unregistered run")
        c = read(d/"config.json")
        b = c.get("micro_eval",4)
        names = DEV if b == 4 else DUAL
        check(b in (1,4) and c["action"] == "eval" and c["label"] == reg["label"]
              and list(c["manifests"]) == sorted(str(root/"manifests"/(p+".jsonl")) for p in names)
              and sorted(c["panels"]) == sorted(names) and (c["start"],c["stop"],c["stride"]) == (0,None,1)
              and c["k"] == 64 and c["slots"] == [0] and c["ref_k"] == c["taps"] == [16] and c["side"] == 448
              and "wide" in c["routes"] and c.get("control","aligned") == "aligned"
              and not any(c.get(k) for k in ("spatial","bridge","mass_base","content_control",
                                              "pixel_mirror","pool","prefix_distance")), "unexpected protocol")
        if not set(names) <= panels.keys():
            panels = load_panels(root/"manifests", names, 1, files)
        locks, dest = defaultdict(dict), defaultdict(dict)
        run = fo.collect(d,panels,1,tok,locks,dest,files)
        a = c["adapter"]
        arm = a+"/wide"
        key = b,a
        check(key not in records and run["batches"] == [b], "duplicate arm or mixed batches")
        proto = run["protocol"]
        for k in ("model_revision","dataset_revision","precision","attention","template_sha256","seed"):
            stable(shared,k,proto[k],"host protocol")
        stable(weights,a,proto,"same adapter across batches")
        check(locks["budget"][arm] == [16,64], "wide token count")
        missing = 0
        for panel in DEV:
            for row in panels[panel]:
                vid = row["view_id"]
                ref = row["support_view_ids"][0]
                r = locks["reference"][ref]
                q = locks["image"][arm,vid][0]
                check(r["meta"]["name"] == "pool" and q["meta"]["name"] == "wide" and
                      q["sources"] == [[v] for v in q["idx"]], "not raw wide and pooled support")
                stable(shared,("ref",ref),r,"reference")
                stable(shared,("raw",vid),locks["route"]["wide",vid],"wide features")
                for f in fo.FIELDS:
                    stable(shared,(vid,f),locks["positions"][arm,vid,f],"positions across arms")
                if c.get("feature"):
                    check(q["meta"].get("context_source")==c.get("context_source") and
                          q["meta"].get("context_control")==c.get("context_control"),"content intervention")
                    key_input=(c.get("context_source",c["feature"]),c.get("context_control"),
                               c.get("quadrant_flip"),c.get("type_control"),vid)
                    stable(signatures,key_input,q["extra_sha256"],"same evidence input")
                    if "adapted_sha256" in q:
                        stable(signatures,(a,vid,"adapted"),q["adapted_sha256"],"same adapted output")
                    else:
                        missing += 1
        records[key] = dest[arm]
        runs.append(dict(label=c["label"],adapter=a,card=digest(card),evidence=digest(d/"evidence.json"),
                         missing_adapted=missing,**run))
    for a in weights:
        if (1,a) not in records or (4,a) not in records:
            continue
        x,y = records[4,a],records[1,a]
        check(x.keys() <= y.keys(), "B4/B1 overlap")
        for f in fo.FIELDS:
            pairs = [(p,y[k]) for k,p in x.items() if p["field"] == f]
            replay.append(dict(adapter=a,field=f,n=len(pairs),
                               first_changes=sum(p["first_id"] != q["first_id"] for p,q in pairs),
                               score_changes=sum(p["logits"] != q["logits"] for p,q in pairs),
                               max_abs=max(abs(m-n) for p,q in pairs for m,n in zip(p["logits"],q["logits"]))))
    rows = [dict(r,source_panel=p) for p in DEV for r in panels[p] if r["visibility"]=="visible"]
    check(len(rows)==len({r["group_id"] for r in rows})==192,"positive coverage")
    rev = {}
    if "dev1_rev" in panels:
        for p in DEV:
            rev.update(fo.validate_menus(panels[p],panels[p+"_rev"]))
    return rows,rev,records,dict(runs=runs,files=files,replay=replay,tokenizer=td)


def decoded(rows, rev, predictions, field):
    menu = tuple(x for x in swap.MENUS[field] if x != NONE)
    target = np.array([menu.index(swap.truth(r,field)) for r in rows])
    scores,raw,letter = [],[],[]
    for views in (rows,[rev[r["view_id"]] for r in rows]) if rev else (rows,):
        zs,first,pick = [],[],[]
        for r in views:
            q = r["questions"][field]
            p = predictions[q["question_id"]]
            z = {k:v for k,v in zip(p["option_order"],p["logits"],strict=True) if k != NONE}
            check(z.keys()==set(menu),"concrete option set")
            zs.append([z[s] for s in menu])
            first.append(q["option_ids"].get(p["pred"]) == q["semantic_answer"])
            pick.append(menu.index(max(z,key=z.get)))
        scores.append(zs)
        raw.append(first)
        letter.append(pick)
    return target,np.array(scores,float),np.array(raw),np.array(letter)


def singles(target, scores, raw, pick):
    """Keep the original letter tie rule and a separate, order-invariant fractional credit."""
    out = {}
    dual = len(scores)==2
    for k,mode in enumerate(("original","shifted","mean") if dual else ("original",)):
        z = scores.mean(0) if mode=="mean" else scores[k]
        choice = z.argmax(1) if mode=="mean" else pick[k]
        truth = z[np.arange(len(z)),target]
        rival = z.copy()
        rival[np.arange(len(z)),target] = -np.inf
        gap = truth - rival.max(1)
        stats = dict(unique=gap>0,credit=swap.credit(z,target),margin=gap,
                     tie=(z==z.max(axis=1,keepdims=True)).sum(1)>1)
        if mode!="mean":
            stats.update(actual=raw[k],specific=choice==target)
        out[mode]=stats
    if dual:
        a,b = out["original"],out["shifted"]
        stable_unique = ~a["tie"] & ~b["tie"]
        out["orders"] = dict(flip=pick[0]!=pick[1],unique_flip=stable_unique & (pick[0]!=pick[1]),
                             both_unique_answers=stable_unique, unique=a["unique"] & b["unique"],
                             actual=a["actual"] & b["actual"], specific=a["specific"] & b["specific"],
                             rescued=~a["specific"] & b["specific"],lost=a["specific"] & ~b["specific"])
    return out


def matches(rows,rev,field):
    edges,sets = swap.edges(rows,field)
    other = "loc" if field=="type" else "type"
    tags = {k:np.array(sets[k],int) for k in ("all","same_"+other,"same_"+other+"_area2")}
    tags["area2"] = np.array([n for n,(i,j) in enumerate(edges) if
        max(rows[i]["mask_pixels"],rows[j]["mask_pixels"]) < 2*min(rows[i]["mask_pixels"],rows[j]["mask_pixels"])],int)
    letter, exact = [],[]
    for i,j in edges:
        def qs(n):
            r=rows[n]
            return [r["questions"][field]] + ([rev[r["view_id"]]["questions"][field]] if rev else [])
        a,b = qs(i),qs(j)
        truth = (a[0]["semantic_answer"],b[0]["semantic_answer"])
        def slots(q):
            return [next(k for k,v in q["option_ids"].items() if v==s) for s in truth]
        letter.append([[slots(p)==slots(q) for q in b] for p in a])
        exact.append([[p["prompt"]==q["prompt"] for q in b] for p in a])
    return edges,tags,{"same_letters":np.array(letter),"same_prompt":np.array(exact)}


def differences(target,scores,edges):
    i,j=edges.T
    a,b=target[i],target[j]
    x=(scores[:,i,a]-scores[:,i,b]).T
    y=(scores[:,j,b]-scores[:,j,a]).T
    return x,y


def pair_stats(x,y):
    gap=x+y
    return dict(gap=gap, direction=(gap>0)+.5*(gap==0), tie=gap==0, win=gap>0,
                both_over_foil=(x>0)&(y>0),swapped=(x<0)&(y<0))


def paired(rows,rev,field,decoded_field,single):
    edges,tags,controls = matches(rows,rev,field)
    target,scores,_,_ = decoded_field
    x,y = differences(target,scores,edges)
    dual = len(scores)==2
    a,b = edges.T
    for mode,k in (("original",0),("shifted",1),("mean",None)) if dual else (("original",0),):
        left,right = (x.mean(1),y.mean(1)) if k is None else (x[:,k],y[:,k])
        m = pair_stats(left,right)
        m["double_unique"] = single[mode]["unique"][a] & single[mode]["unique"][b]
        m["double_joint"] = single[mode]["joint_unique"][a] & single[mode]["joint_unique"][b]
        if mode=="mean":
            gap=x+y
            m.update(both_orders_win=(gap>0).all(1),opposite=gap[:,0]*gap[:,1]<0)
        for tag,indices in tags.items():
            if tag=="all" or mode == ("mean" if dual else "original"):
                yield tag,mode,edges[indices],{key:v[indices] for key,v in m.items()}
    # Collapse repeated eligible order combinations within each edge before resampling.
    for tag,mask in controls.items():
        idx = mask.any((1,2))
        selected = mask[idx]
        n = selected.sum((1,2))
        left = (x[idx,:,None]*selected).sum((1,2))/n
        right = (y[idx,None,:]*selected).sum((1,2))/n
        yield tag,"aligned",edges[idx],pair_stats(left,right)


def measurements(rows,rev,records):
    data = {f:decoded(rows,rev,records,f) for f in ATTRS}
    single = {f:singles(*v) for f,v in data.items()}
    ids = np.arange(len(rows))[:,None]
    for mode in single["type"]:
        a,b = (single[f][mode] for f in ATTRS)
        joint = {k:a[k]*b[k] for k in ("specific","actual","unique","credit") if k in a}
        for f in ATTRS:
            yield ("image",f,"all",mode),ids,single[f][mode].copy()
        yield ("image","type_loc","all",mode),ids,joint
        for f in ATTRS:
            single[f][mode]["joint_unique"] = joint["unique"]
    for f in ATTRS:
        for tag,mode,edges,values in paired(rows,rev,f,data[f],single[f]):
            yield ("pair",f,tag,mode),edges,values


def estimates(rows,units,metrics,draws,seed):
    """Cluster bootstrap on products retains shared endpoints and all matched arms."""
    if not len(units):
        return
    products = np.array([rows[i]["category"] for i in units[:,0]])
    matrix = np.column_stack(list(metrics.values())).astype(float)
    reps = bootstrap(matrix,products,draws,seed)
    averages = np.stack([matrix[products==p].mean(0) for p in np.unique(products)])
    for j,metric in enumerate(metrics):
        v = matrix[:,j]
        yield dict(metric=metric,n=len(v),images=len(np.unique(units)),products=len(averages),
                   mean=v.mean(),macro=averages[:,j].mean(),up=int((v>0).sum()),down=int((v<0).sum()),
                   **interval(None if reps is None else reps[:,j]))


def summaries(rows,units,values,base,draws,seed):
    for arm,metrics in values.items():
        for ref in (["",base] if base and arm!=base else [""]):
            def diff(k):
                a = metrics[k].astype(float)
                return a-values[ref][k].astype(float) if ref else a
            table = {k:diff(k) for k in metrics}
            if ref and "gap" in table:
                table["reverse_to_win"] = (values[ref]["gap"]<0)&(metrics["gap"]>0)
                table["win_to_reverse"] = (values[ref]["gap"]>0)&(metrics["gap"]<0)
            for record in estimates(rows,units,table,draws,seed):
                yield dict(adapter=arm,base=ref,**record)
            if "gap" in metrics:
                keep = ~metrics["tie"]
                if ref:
                    keep = keep & ~values[ref]["tie"]
                for record in estimates(rows,units[keep],dict(no_tie_win=diff("win")[keep]),draws,seed):
                    yield dict(adapter=arm,base=ref,**record)


def tables(rows,rev,records,base,draws,seed):
    output = defaultdict(list)
    for batch in sorted({k[0] for k in records}):
        arms = {a:r for (b,a),r in records.items() if b==batch}
        check(base is None or base in arms, f"B{batch} missing base {base}")
        inputs,results = {},defaultdict(dict)
        for name,arm in arms.items():
            for key,units,metrics in measurements(rows,rev if batch==1 else {},arm):
                check(np.array_equal(inputs.setdefault(key,units),units), "arm pair alignment")
                results[key][name]=metrics
        for key,values in results.items():
            units=inputs[key]
            scope,field,subset,mode=key
            info=dict(batch=batch,scope=scope,field=field,subset=subset,mode=mode)
            output["coverage"].append(dict(**info,n=len(units),images=len(np.unique(units)),
                products=len({rows[i]["category"] for i in units[:,0]})))
            for record in summaries(rows,units,values,base,draws,seed):
                output["estimates"].append(dict(**info,**record))
            if scope=="pair" and subset in ("all","same_letters","same_prompt"):
                for arm,metrics in values.items():
                    for (i,j),v in zip(units,metrics["gap"],strict=True):
                        output["gaps"].append(dict(**info,adapter=arm,left=rows[i]["group_id"],
                            right=rows[j]["group_id"],category=rows[i]["category"],camera=rows[i]["camera"],
                            a=swap.truth(rows[i],field),b=swap.truth(rows[j],field),gap=v))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--base")
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args = parser.parse_args(argv)
    root=Path(os.environ["LT_ROOT"]).resolve()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4
          and args.seed>=0 and args.bootstrap>=0, "CPU only up to four cores, nonnegative seed/draws")
    check(args.out.parent.resolve()==root/"scores" and args.out.name.startswith("attribute-response-")
          and not args.out.exists(), "expected new attribute-response-* output")
    rows,rev,records,meta=collect(root,args.runs)
    tables_by_name=tables(rows,rev,records,args.base,args.bootstrap,args.seed)
    args.out.mkdir()
    outputs={}
    for name,table in tables_by_name.items():
        path=args.out/(name+".csv")
        with path.open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        outputs[path.name]=digest(path)
    scorer={m:digest(EXP/"lt"/(m+".py")) for m in
            ("attribute_response","score","score_io","control_score","field_order","swap_score")}
    summary=dict(**meta,outputs=outputs,scorer=scorer,python=sys.version,numpy=np.__version__,
                 bootstrap=args.bootstrap,seed=args.seed,base=args.base,
                 command=[sys.executable,"-m","lt.attribute_response",*(sys.argv[1:] if argv is None else argv)])
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(args.out,digest(args.out/"summary.json"))


if __name__=="__main__":
    main()
